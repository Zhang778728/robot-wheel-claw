"""拧螺母离线/Mock回归。所有数据为测试夹具；禁止构造真实Bus。"""
from dataclasses import replace
import copy
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import initialize_robot as init
import nut_motion as nm
import nut_safety as ns
import nut_calibration as nc
import nut_analysis as na

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'matlab_sim/output/nut_optimization'


def fixture():
    model=nm.Kinematics()
    anchors=nm.encode(model,np.zeros((4,4)),{i:2048 for i in init.ALL_IDS})
    rows={i:dict(model=1000 if i not in init.POSITION_MODE_IDS else 1100,
        mode=nm.NutHardware.operating_modes[i],min=0,max=4095,offset=0,
        position=anchors[i],velocity=0,current_raw=10,torque=1,drive=0,error=0,
        watchdog=50,current_limit=648,velocity_limit=200,temperature_limit=80,
        min_voltage=100,max_voltage=160,input_voltage_raw=120,temperature_c=25,
        realtime_tick=100,_sequence=1,_sample_monotonic_s=1.,config_age_s=0.) for i in init.ALL_IDS}
    history_path=ROOT/'matlab_sim/data/servo_limits_snapshot.json'
    historical=json.loads(history_path.read_text(encoding='utf-8')) if history_path.exists() else {'servos':[]}
    for r in historical['servos']:
        rows[r['id']].update(model=r['model_number'],min=r['min_ticks'],max=r['max_ticks'])
    return model,anchors,rows


def config(**kwargs):
    model=nm.Kinematics()
    # 45 mm只是离线夹持偏置夹具，不是实物测量结果。
    return replace(nm.NutConfig(60-model.fk(0,np.zeros(4))[2],45),**kwargs)


class Offline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bus_guard=patch.object(init,'Bus',side_effect=AssertionError('测试禁止连接硬件'))
        cls.bus_guard.start()
        OUTPUT.mkdir(parents=True,exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        cls.bus_guard.stop()


class GeometryTests(Offline):
    def test_lead_angles_and_directions(self):
        for angle,height in zip((5,10,30,90,180,360),(.0625,.125,.375,1.125,2.25,4.5)):
            self.assertEqual(nm.thread_rise(angle),height)
            self.assertEqual(nm.thread_rise(-angle),-height)
        np.testing.assert_allclose(nm.thread_position([1,2,3],360,axis=[1,0,0]),[5.5,2,3])
        with self.assertRaises(ValueError): nm.thread_position([0,0,0],5,axis=[0,0,2])

    def test_multiturn_signed_position(self):
        self.assertEqual(init.signed(0xfffff800),-2048)
        self.assertEqual(nm.wrist_angle(2048,-2048),360)
        self.assertEqual(nm.wrist_angle(2048,-6144),720)
        self.assertEqual(nm.wrist_angle(2048,6144,1),360)

    def test_configuration_and_manual_gates(self):
        config().validate()
        with self.assertRaises(ValueError): config().validate_execution()
        valid=config(lead_confirmed=True,direction_confirmed=True,remaining_engagement_mm=6,trial_confirmed=True)
        valid.validate_execution()
        for changes in ({'max_left_a':.21},{'contact_left_a':.09},{'max_wrist_a':.31},
                        {'grip_height_mm':23},{'grip_drop_mm':0},{'angle_deg':7},
                        {'speed_deg_s':float('nan')},{'remaining_engagement_mm':5},
                        {'rotation_sign':1},{'trial_mode':False}):
            with self.subTest(changes=changes),self.assertRaises(ValueError): replace(valid,**changes).validate_execution()

    def test_full_offline_path_and_ground_clearance(self):
        m,a,r=fixture(); c=config(); p=nm.build_plan(c,a,r,m)
        self.assertLessEqual(p.quantization_peak_mm,c.sync_tolerance_mm)
        np.testing.assert_allclose(p.axis_xy,[301.33866566,221.83556624],atol=1e-6)
        for q in p.approach:
            self.assertGreaterEqual(m.fk(1,q[1])[2]+p.body_before_mm,c.swept_down_mm-1e-6)
        for path in (p.squat,p.approach,p.rise):
            self.assertTrue(np.all(path>=p.lower-1e-7)); self.assertTrue(np.all(path<=p.upper+1e-7))
            self.assertLess(np.max(abs(np.diff(path,axis=0))),15)
        for k in nm.SUPPORT:
            np.testing.assert_allclose(m.fk(k,p.rise[-1,k])-m.fk(k,p.rise[0,k]),[0,0,-4.5],atol=1e-6)
        OUTPUT.joinpath('kinematics_result.json').write_text(json.dumps(dict(source='offline_historical_limits',
            test_grip_drop_mm=45,not_measured=True,axis_xy=p.axis_xy.tolist(),
            quantization_peak_mm=p.quantization_peak_mm,body_height_mm=c.body_height_mm,
            samples=dict(squat=len(p.squat),approach=len(p.approach),rise=len(p.rise))),indent=2),encoding='utf-8')

    def test_tiny_rise_quantization_not_overclaimed(self):
        m,a,r=fixture(); p=nm.build_plan(config(angle_deg=5,total_angle_deg=5),a,r,m)
        self.assertGreater(p.quantization_peak_mm,nm.thread_rise(5))
        with self.assertRaises(ValueError): nm.build_plan(config(sync_tolerance_mm=.1),a,r,m)

    def test_joint_limit_precheck(self):
        m,a,r=fixture(); r[8]['max']=2200
        with self.assertRaises(ValueError): nm.build_plan(config(),a,r,m)

    def test_support_pose_and_degeneracy(self):
        a=np.array([[0.,0,0],[1,0,0],[0,1,0]])
        rot,t,res=nm.support_pose(a,a-[.1,.2,4.5])
        np.testing.assert_allclose(rot,np.eye(3),atol=1e-12)
        np.testing.assert_allclose(t,[.1,.2,4.5]); self.assertLess(max(res),1e-12)
        with self.assertRaises(ns.Fault): nm.support_pose(np.zeros((3,3)),np.zeros((3,3)))


class ContactTests(Offline):
    def detector(self,**kw):
        d=nm.ContactDetector(100,0,.01,.001,.08,**kw)
        d.update(0.,dict(position=90,current_raw=5,velocity=-2),80)
        return d

    def feed(self,d,position=80,current=40,goal=70,velocity=0,start=.05):
        found=False
        for n in range(15): found=d.update(start+n*.05,dict(position=position,current_raw=current,velocity=velocity),goal) or found
        return found

    def test_single_and_double_contact(self):
        left,right=self.detector(motor_id=10),self.detector(motor_id=11)
        self.assertTrue(self.feed(left)); self.assertFalse(self.feed(right,current=4))
        self.assertTrue(self.feed(right,start=.8))

    def test_noise_or_motion_alone_not_contact(self):
        self.assertFalse(self.feed(self.detector(),current=5))
        self.assertFalse(self.feed(self.detector(),velocity=-2))
        self.assertFalse(self.feed(self.detector(),goal=80))
        d=self.detector()
        for n in range(15):
            self.assertFalse(d.update(.05+n*.05,dict(position=80,current_raw=50 if n%3==0 else 5,velocity=0),70))

    def test_closed_end_is_not_contact(self):
        self.assertFalse(self.feed(self.detector(),position=10,goal=0))

    def test_feedback_gap_clears_contact_window(self):
        d=self.detector()
        for t in (.05,.1,.15,.2): d.update(t,dict(position=80,current_raw=40,velocity=0),70)
        self.assertFalse(d.update(1.,dict(position=80,current_raw=40,velocity=0),70))
        self.assertFalse(d.update(1.05,dict(position=80,current_raw=40,velocity=0),70))

    def test_effective_dynamic_threshold_and_no_extrapolation(self):
        baseline=Mock(); baseline.estimate.return_value=dict(p95_a=.10,source='dynamic_bin')
        d=self.detector(dynamic=baseline,require_dynamic=True)
        self.assertFalse(self.feed(d,current=40)); self.assertAlmostEqual(d.threshold,.12)
        self.assertTrue(self.feed(d,current=50,start=.8))
        baseline.estimate.return_value=None
        with self.assertRaises(ns.Fault): d.update(1.6,dict(position=80,current_raw=40,velocity=0),70)


class MonitorTests(Offline):
    def setUp(self):
        self.m,self.a,self.r=fixture()
        self.monitor=ns.WholeBodyMonitor(copy.deepcopy(self.r),nm.NutHardware.operating_modes,self.a)

    def test_valid_all24_and_duplicate_rejection(self):
        self.monitor.check(self.r,self.a,1.)
        with self.assertRaises(ns.Fault): self.monitor.check(self.r,self.a,1.01)

    def test_all_fault_channels(self):
        cases=[('torque',0),('mode',5),('drive',1),('error',32),('watchdog',255),('offset',1),
               ('temperature_c',80),('input_voltage_raw',90),('position',5000),
               ('current_raw',648),('_sample_monotonic_s',0),('config_age_s',3)]
        for field,value in cases:
            with self.subTest(field=field):
                r=copy.deepcopy(self.r); r[0][field]=value
                with self.assertRaises(ns.Fault): self.monitor.check(r,self.a,1.)

    def test_missing_id(self):
        del self.r[20]
        with self.assertRaises(ns.Fault): self.monitor.check(self.r,self.a,1.)

    def test_support_counter_rotation_cannot_cancel(self):
        self.r[4]['position']+=9; self.r[5]['position']-=9
        with self.assertRaisesRegex(ns.Fault,'支撑轮'): self.monitor.check(self.r,self.a,1.)

    def test_sustained_overcurrent(self):
        self.monitor.policies={'0':dict(peak_a=.2,sustained_a=.05,sustained_s=.2)}
        self.r[0]['current_raw']=25
        self.monitor.check(self.r,self.a,1.)
        for r in self.r.values(): r.update(_sequence=2,_sample_monotonic_s=1.25,realtime_tick=350)
        with self.assertRaisesRegex(ns.Fault,'持续过流'): self.monitor.check(self.r,self.a,1.25)

    def test_frozen_device_clock(self):
        for seq,now in enumerate((1.,1.1,1.45),1):
            for r in self.r.values(): r.update(_sequence=seq,_sample_monotonic_s=now)
            if seq<3: self.monitor.check(self.r,self.a,now)
            else:
                with self.assertRaisesRegex(ns.Fault,'时钟'): self.monitor.check(self.r,self.a,now)


class SyncTests(Offline):
    def test_feedback_driven_no_unbounded_lift_on_wrist_stall(self):
        s=nm.SyncCoordinator(config())
        for _ in range(50): out=s.update(0,0,0,0,30,.05)
        self.assertLessEqual(s.angle,1.5)
        self.assertLessEqual(out['rise_mm'],nm.thread_rise(1.5)+1e-9)
        with self.assertRaises(ns.Fault):
            for _ in range(70): s.update(0,0,16,0,30,.05)

    def test_support_lag_bounded_correction_and_timeout(self):
        s=nm.SyncCoordinator(config(),angle=90,rise=.5)
        out=s.update(90,.4,0,10,180,.05)
        self.assertEqual(out['state'],'correct'); self.assertEqual(out['angle_deg'],90)
        self.assertGreater(out['rise_mm'],.5)
        self.assertLessEqual(out['rise_mm']-.5,.01)
        self.assertLessEqual(abs(out['correction_mm']),.2)
        with self.assertRaisesRegex(ns.Fault,'恢复同步'):
            for _ in range(70): s.update(90,.4,0,10,180,.05)

    def test_recovery_and_sync_abort(self):
        s=nm.SyncCoordinator(config(),angle=90,rise=1.125)
        s.update(90,1.125,9,0,180,.05)
        self.assertEqual(s.update(90,1.125,0,0,180,.05)['state'],'advance')
        with self.assertRaises(ns.Fault): s.update(0,1.3,0,0,180,.05)
        with self.assertRaises(ns.Fault): s.update(0,0,0,0,180,.5)

    def test_normal_profile_speed_step_and_monotonic_angle(self):
        c=config(); s=nm.SyncCoordinator(c); angle=rise=0.; last_speed=0.
        for _ in range(100):
            out=s.update(angle,rise,0,0,90,.05)
            speed=(out['angle_deg']-angle)/.05
            self.assertGreaterEqual(speed,0); self.assertLessEqual(speed,c.speed_deg_s+1e-8)
            self.assertLessEqual(speed-last_speed,c.wrist_accel_deg_s2*.05+1e-8)
            self.assertLessEqual(abs(out['rise_mm']-rise),min(c.axial_step_mm,c.axial_speed_mm_s*.05)+1e-8)
            angle,rise,last_speed=out['angle_deg'],out['rise_mm'],speed


class MockBus:
    def __init__(self):
        _,self.anchors,self.rows=fixture()
        for r in self.rows.values(): r.update(torque=0,watchdog=0)
        self.writes=[]; self.registers={}; self.jump=False
    def snapshot(self,ids): return copy.deepcopy(self.rows)
    def read(self,i,address,size):
        if (i,address) in self.registers: return self.registers[i,address]
        names={v[0]:k for k,v in ns.REGISTERS.items()}
        name=names.get(address)
        if address==132 and self.jump: return self.rows[i]['position']+4096
        return self.rows[i].get(name,0)
    def write(self,i,address,size,value):
        self.writes.append((i,address,size,value)); self.registers[i,address]=value


class ModeAndCalibrationTests(Offline):
    def test_current_conversion_per_model_and_unknown(self):
        for model in (1000,1100,1120):
            self.assertAlmostEqual(ns.current_a(model,65535),-.00269)
            self.assertAlmostEqual(ns.current_a(model,-20),-.0538)
        with self.assertRaises(ValueError): ns.current_a(999,10)
        self.assertEqual(ns.profile_units(1000,12,200),9)
        with self.assertRaises(ValueError): ns.profile_units(1000,0,200)

    def test_public_mode_unchanged(self):
        init.resolve_operating_modes(nm.NutHardware.operating_modes)
        modes=dict(nm.NutHardware.operating_modes); modes[9]=5
        with self.assertRaises(ValueError): init.resolve_operating_modes(modes)

    def test_mode5_preview_no_writes(self):
        b=MockBus(); out=ns.Mode5Backend().configure(b,{10:.1},supported=True,unloaded=True,acknowledged=True)
        self.assertEqual(b.writes,[]); self.assertFalse(out['hardware_verified'])

    def test_mode5_torque_off_only_no_current_limit_writes(self):
        b=MockBus(); out=ns.Mode5Backend().configure(b,{9:.1,10:.1,11:.1},supported=True,unloaded=True,acknowledged=True,dry_run=False)
        self.assertFalse(out['hardware_verified'])
        self.assertTrue(all(a not in (38,64) for _,a,_,_ in b.writes))
        self.assertTrue(all(i in (9,10,11) for i,_,_,_ in b.writes))
        self.assertLessEqual(out['rows'][0]['goal_current']*.00269,.1)

    def test_mode5_rejects_loading_unknown_model_and_reference_jump(self):
        for change in ('torque','model','jump'):
            b=MockBus()
            if change=='torque': b.rows[0]['torque']=1
            elif change=='model': b.rows[9]['model']=1100
            else: b.jump=True
            with self.subTest(change=change),self.assertRaises((ValueError,RuntimeError)):
                ns.Mode5Backend().configure(b,{9:.1},supported=True,unloaded=True,acknowledged=True,dry_run=False)
            self.assertFalse(any(a==64 for _,a,_,_ in b.writes))

    def test_pending_template_cannot_authorize_formal_grip(self):
        with tempfile.TemporaryDirectory(dir=OUTPUT) as folder:
            summary=nc.create_template(folder)
            self.assertEqual(summary['samples'],0); self.assertEqual(summary['status'],'pending')
            d=json.loads((Path(folder)/'current_baseline.json').read_text(encoding='utf-8'))
            with self.assertRaises(ValueError): nc.validate_profile(d,require_validated=True)
            self.assertIsNone(d['motors']['10']['hold_target_a'])
            self.assertEqual(list(Path(folder).glob('*.png')),[])

    def test_dynamic_baseline_coverage(self):
        d=nc.template(); d['baseline_bins']=[dict(motor_id=10,direction='close',count=5,
            angle_min_deg=0,angle_max_deg=5,angle_center_deg=2,speed_min_deg_s=0,speed_max_deg_s=2,
            speed_center_deg_s=1,mean_a=.02,std_a=.001,p95_a=.025)]
        b=nc.DynamicBaseline(d)
        self.assertEqual(b.estimate(10,2,1,'close')['p95_a'],.025)
        self.assertIsNone(b.estimate(11,2,1,'close')); self.assertIsNone(b.estimate(10,8,1,'close'))

    def test_optional_sensors_and_research_interfaces(self):
        self.assertIsNone(ns.ExternalMeasurements().read(1)['roll_deg'])
        self.assertFalse(ns.ExternalMeasurements(lambda:dict(source='mock',monotonic_s=0,roll_deg=0)).read(1)['valid'])
        self.assertFalse(ns.ExternalMeasurements(lambda:dict(source='mock',monotonic_s=1,valid=False,roll_deg=0)).read(1)['valid'])
        self.assertIsNone(ns.estimated_joint_torque(1,2,3,4))
        self.assertIsNone(ns.constrained_wrench([1]*4,np.zeros((6,4))))
        with self.assertRaises(ValueError): ns.constrained_wrench([1]*4,np.zeros((6,4)),np.eye(6),validated=True)
        with self.assertRaises(ValueError): ns.compliant_height(1,.1)
        self.assertEqual(ns.compliant_height(1),1)


class FakeIO:
    data_source='mock'
    mutated=True
    def __init__(self):
        self.model,self.targets,self.initial_rows=fixture()
        self.operating_modes=nm.NutHardware.operating_modes
        self.sent=[]; self.closed=False; self.sequence=0
        self.cfg=Mock(steer_speed=12.)
    def initialize(self,cancel): return dict(self.targets)
    def read(self):
        self.sequence+=1
        rows=copy.deepcopy(self.initial_rows)
        for i,r in rows.items(): r.update(position=self.targets[i],_sequence=self.sequence,
            _sample_monotonic_s=nm.time.monotonic(),realtime_tick=self.sequence%32768)
        return rows
    def send(self,t): self.targets=dict(t); self.sent.append(dict(t))
    def close(self): self.closed=True; return []


class ControlTests(Offline):
    def controller(self):
        hw=FakeIO(); c=nm.NutController('MOCK',0,backend=hw)
        c.initial=c.targets=dict(hw.targets); c.log=io.StringIO()
        c.monitor=ns.WholeBodyMonitor(hw.initial_rows,hw.operating_modes,hw.targets)
        c.c=config(); c.safety.transition(ns.SafetyState.READY)
        return c

    def test_gui_stop_request_prevents_read_and_send(self):
        c=self.controller(); c.stop.set(); c.io.read=Mock(side_effect=AssertionError('must not read'))
        with self.assertRaises(InterruptedError): c.tick()
        with self.assertRaises(InterruptedError): c.send(c.targets)
        self.assertEqual(c.io.sent,[])

    def test_stale_send_and_limits(self):
        c=self.controller()
        with self.assertRaises(ns.Fault): c.send(c.targets)
        c.feedback_at=nm.time.monotonic(); t=dict(c.targets); t[0]=5000
        with self.assertRaises(RuntimeError): c.send(t)

    def test_grip_loss_and_fault_sample_preserved(self):
        c=self.controller(); c.held=True; c.low_since={10:nm.time.monotonic()-1}
        c.grip_positions={i:c.targets[i] for i in nm.PAIR}
        c.hold_bands={i:dict(min_a=.07,max_a=.2) for i in nm.PAIR}
        with self.assertRaisesRegex(ns.Fault,'保持电流'): c.tick()
        self.assertEqual(json.loads(c.log.getvalue())['kind'],'sample')

    def test_pause_preserves_reference_and_monitors(self):
        c=self.controller(); c.reference={'zero':123}; c.pause.set(); original=c._read_tick
        def read():
            r=original()
            if c.safety.state==ns.SafetyState.PAUSED: c.pause.clear()
            return r
        c._read_tick=read; c.tick()
        self.assertEqual(c.reference,{'zero':123}); self.assertFalse(c.io.closed)
        self.assertEqual(c.safety.state,ns.SafetyState.READY)
        events=[json.loads(v)['kind'] for v in c.log.getvalue().splitlines()]
        self.assertIn('paused',events); self.assertIn('resumed',events)

    def test_fault_state_cannot_resume(self):
        state=ns.SafetyMachine()
        with self.assertRaises(ns.Fault): state.transition(ns.SafetyState.PAUSED,healthy=True)
        state.transition(ns.SafetyState.READY); state.transition(ns.SafetyState.PAUSED,healthy=True)
        state.transition(ns.SafetyState.EMERGENCY)
        with self.assertRaises(ns.Fault): state.transition(ns.SafetyState.MOVING)
        state.transition(ns.SafetyState.RELEASING); state.transition(ns.SafetyState.UNCONFIRMED)
        with self.assertRaises(ns.Fault): state.transition(ns.SafetyState.PAUSED,healthy=True)

    def test_communication_failure_releases_and_records(self):
        c=self.controller(); c.io.read=Mock(side_effect=RuntimeError('mock communication loss'))
        with tempfile.TemporaryDirectory(dir=OUTPUT) as d,patch.object(nm,'OUTPUT',Path(d)):
            c.run()
            self.assertTrue(c.io.closed)
            summary=json.loads((c.experiment_dir/'experiment_summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['data_source'],'mock'); self.assertTrue(summary['release_confirmed'])
            self.assertFalse(summary['hardware_test_performed']); self.assertFalse(summary['nut_success_verified'])
            self.assertTrue(any(e['kind']=='error' for e in summary['events']))

    def test_segmented_turn_keeps_one_reference(self):
        c=self.controller(); c.c=config(angle_deg=5,total_angle_deg=10)
        plan=nm.build_plan(c.c,c.initial,c.io.initial_rows,c.model)
        c.targets=nm.encode(c.model,plan.approach[-1],c.initial); c.io.targets=dict(c.targets)
        clock=[100.]
        def tick():
            clock[0]+=.05; c.last_ui=clock[0]; c.feedback_at=clock[0]
            c.rows=c.io.read(); return c.rows
        with patch.object(nm.time,'monotonic',side_effect=lambda:clock[0]):
            c.tick=tick; c.turn(plan); ref=c.reference
            self.assertEqual(c.cumulative_target_deg,5)
            c.turn(plan)
            self.assertIs(c.reference,ref); self.assertEqual(c.cumulative_target_deg,10)
            self.assertAlmostEqual(nm.wrist_angle(ref['zero'],c.targets[9]),10,delta=nm.TICK_DEG)
            self.assertTrue(all(t[9]<=ref['zero'] for t in c.io.sent))
        self.assertEqual(sum(json.loads(v)['kind']=='thread_reference' for v in c.log.getvalue().splitlines()),1)

    def run_mock_grip(self, both):
        c=self.controller(); c.closed={10:2000,11:2000}; clock=[100.]
        positions={i:2048 for i in nm.PAIR}
        def tick():
            clock[0]+=.05; c.last_ui=c.feedback_at=clock[0]
            rows=c.io.read()
            for i,floor in ((10,2020),(11,2022)):
                previous=positions[i]; positions[i]=max(floor,c.targets[i])
                rows[i].update(position=positions[i],velocity=-2 if previous!=positions[i] else 0,
                    current_raw=40 if c.targets[i]<floor and (both or i==10) else 5)
            c.rows=rows
            return rows
        with patch.object(nm.time,'monotonic',side_effect=lambda:clock[0]):
            c.tick=tick; c.gate=Mock()
            if both: c.grip()
            else:
                with self.assertRaisesRegex(RuntimeError,'单侧受阻'): c.grip()
        return c

    def test_full_double_contact_and_stable_trial_grip(self):
        c=self.run_mock_grip(True)
        self.assertTrue(c.held); self.assertEqual(set(c.grip_positions),{10,11})
        self.assertTrue(all(v['detected'] for v in c.contact_info.values()))
        self.assertEqual(c.gate.call_count,1)
        self.assertTrue(all(v['target_a'] is None for v in c.hold_bands.values()))

    def test_single_contact_timeout_does_not_start_rotation(self):
        c=self.run_mock_grip(False)
        self.assertFalse(c.held); self.assertIsNone(c.reference)
        self.assertTrue(all(t[9]==c.initial[9] for t in c.io.sent))

    def test_trial_grip_establishment_never_tightens(self):
        c=self.controller(); c.closed={10:1800,11:1800}; c.grip_positions={i:c.targets[i] for i in nm.PAIR}
        c.hold_bands={i:dict(min_a=.02,max_a=.2,target_a=None) for i in nm.PAIR}
        clock=[1.]
        def tick(): clock[0]+=.1; return c.io.read()
        with patch.object(nm.time,'monotonic',side_effect=lambda:clock[0]):
            c.tick=tick; c.establish_grip()
        self.assertEqual(c.io.sent,[])


class ArtifactAndGuiTests(Offline):
    def test_calibration_mock_capture_final_goal_and_release(self):
        hw=FakeIO(); clock=[1.]
        conditions=dict(source='mock',mechanically_supported=True,motion_range_verified=True,
            verified_tick_bounds={'10':[2000,2100]},peak_current_a={'10':.2})
        with tempfile.TemporaryDirectory(dir=OUTPUT) as folder:
            session=nc.CalibrationSession(hw,hw.targets,folder,conditions)
            with patch.object(nm.time,'monotonic',side_effect=lambda:clock[0]),patch.object(nm.time,'sleep',side_effect=lambda dt:clock.__setitem__(0,clock[0]+dt)):
                session.segment('dynamic_open',{10:2052},seconds=1,acknowledged=True)
            self.assertEqual(hw.targets[10],2052)
            with patch.object(nc,'_plot'):
                result=session.close()
            self.assertTrue(hw.closed); self.assertEqual(result['source'],'mock')
            profile=json.loads((Path(folder)/'current_baseline.json').read_text(encoding='utf-8'))
            self.assertTrue(profile['acquired_at_utc']); self.assertTrue(profile['software_sha256'])
            self.assertEqual(profile['conditions']['operating_modes']['10'],4)
            with self.assertRaises(ValueError): nc.validate_profile(profile,require_validated=True)

    def test_calibration_refuses_unknown_loaded_motion(self):
        hw=FakeIO()
        with tempfile.TemporaryDirectory(dir=OUTPUT) as folder:
            session=nc.CalibrationSession(hw,hw.targets,folder,dict(source='mock',mechanically_supported=True,
                motion_range_verified=True,verified_tick_bounds={'10':[2000,2100]},peak_current_a={'10':.2}))
            with self.assertRaises(ValueError): session.segment('contact_trial',{10:2040},acknowledged=True)
            self.assertEqual(hw.sent,[])
            with patch.object(nc,'_plot'): session.close()

    def test_formal_calibration_cannot_cross_modes_or_geometry(self):
        c=config(); data=nc.template()
        with self.assertRaises(ValueError): nc.validate_conditions(data,c,nm.NutHardware.operating_modes)
        data['conditions']=dict(operating_modes={str(i):v for i,v in nm.NutHardware.operating_modes.items()},
            current_limit_evidence='MOCK fixture only',task_geometry={k:getattr(c,k) for k in
                ('body_height_mm','grip_drop_mm','grip_height_mm','opening_rotation_deg','opening_deg','speed_deg_s','lead_mm')})
        nc.validate_conditions(data,c,nm.NutHardware.operating_modes)
        data['conditions']['operating_modes']['10']=5
        with self.assertRaises(ValueError): nc.validate_conditions(data,c,nm.NutHardware.operating_modes)

    def test_log_csv_and_nine_figures_do_not_claim_success(self):
        _,a,rows=fixture()
        with tempfile.TemporaryDirectory(dir=OUTPUT) as folder:
            d=Path(folder); (d/'experiment_config.json').write_text(json.dumps(dict(data_source='mock')),encoding='utf-8')
            sync=dict(kind='sync',monotonic_s=1,wrist_target_angle_deg=5,wrist_actual_angle_deg=4.9,
                theoretical_rise_mm=.06125,support_target_rise_mm=.0625,support_estimated_rise_mm=[.06,.05,.07],
                tcp_estimated_position_mm=[300,220,18.06],tcp_error_mm=[0,0,-.001],e_sync_mm=-.00125,
                axis_error_deg=0,support_spread_mm=.02,sync_state='advance',external={})
            sample=dict(kind='sample',monotonic_s=1.05,timestamp_utc='mock',phase='mock',safety_state='moving',
                rows=rows,targets=a,cycle_s=.05,read_s=.01,external={},contact={10:dict(detected=True,effective_threshold_a=.08)})
            release=dict(kind='released',mutated=True,failed=[])
            (d/'raw_log.jsonl').write_text('\n'.join(json.dumps(v) for v in (sync,sample,release))+'\n',encoding='utf-8')
            result=na.export_experiment(d)
            self.assertFalse(result['nut_success_verified']); self.assertFalse(result['hardware_test_performed'])
            self.assertEqual(len(list((d/'figures').glob('*.png'))),9)
            with (d/'telemetry.csv').open(encoding='utf-8-sig',newline='') as f: exported=list(csv.DictReader(f))
            self.assertEqual(len(exported),24)
            self.assertTrue(all(r['source']=='mock' and r['nut_actual_angle_deg']=='' for r in exported))
            self.assertEqual(next(r for r in exported if r['motor_id']=='10')['effective_threshold_a'],'0.08')

    def test_gui_close_waits_for_worker_and_pause_buttons(self):
        import tkinter as tk
        import nut_turn
        try: root=tk.Tk()
        except tk.TclError as exc: self.skipTest(str(exc))
        root.withdraw()
        try:
            app=nut_turn.NutApp(root,'MOCK',0)
            c=nm.NutController('MOCK',0,backend=FakeIO()); c.thread=Mock(); c.thread.is_alive.return_value=True
            app.controller=c
            app.pause(); self.assertTrue(c.pause.is_set())
            c.events.put(dict(kind='paused')); app.poll()
            self.assertEqual(str(app.resume_button['state']),'normal')
            app.resume(); self.assertFalse(c.pause.is_set())
            app.close(); self.assertTrue(app.closing); self.assertTrue(c.stop.is_set())
            self.assertTrue(root.winfo_exists())
            c.events.put(dict(kind='released',failed=[],mutated=True)); app.poll()
            self.assertEqual(str(app.init_button['state']),'disabled')
            c.thread.is_alive.return_value=False
            app.poll()
        finally:
            try: root.destroy()
            except tk.TclError: pass


if __name__=='__main__': unittest.main(verbosity=2)
