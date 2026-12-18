"""卸力/关闭控制总线后导出拧螺母JSONL；可独立重跑，不访问设备。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from nut_safety import current_a, spec


SYNC_FIELDS = ('wrist_target_angle_deg','wrist_actual_angle_deg','theoretical_rise_mm',
               'support_target_rise_mm','support_estimated_rise_mm','tcp_estimated_position_mm',
               'tcp_error_mm','e_sync_mm','axis_error_deg','support_spread_mm','sync_state')
EXTERNAL_FIELDS = ('nut_actual_angle_deg','body_actual_rise_mm','nut_actual_rise_mm',
                   'roll_deg','pitch_deg','yaw_deg','grip_force_n')
TELEMETRY_FIELDS = ('timestamp_utc','monotonic_s','source','phase','safety_state',
                    'cycle_s','read_s','motor_id','model','mode','torque','goal_tick',
                    'actual_tick','error_tick','current_raw','current_signed_a','current_abs_a',
                    'velocity_deg_s','temperature_c','voltage_v','contact','effective_threshold_a',
                    'sync_sample_monotonic_s',*SYNC_FIELDS,*EXTERNAL_FIELDS)


def export_experiment(directory, *, figures=True):
    directory=Path(directory)
    raw=directory/'raw_log.jsonl'
    config_path=directory/'experiment_config.json'
    config=json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    source=config.get('data_source','unknown')
    sync,series,samples,events={},[],[],[]
    parse_errors=[]
    with (directory/'telemetry.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=TELEMETRY_FIELDS)
        writer.writeheader()
        with raw.open(encoding='utf-8') as file:
            for line_no,line in enumerate(file,1):
                try:
                    e=json.loads(line)
                except json.JSONDecodeError:
                    parse_errors.append(line_no)
                    continue
                kind=e.get('kind')
                if kind=='sync':
                    sync=e
                    series.append(e)
                elif kind=='sample':
                    samples.append(e)
                    for sid,r in e['rows'].items():
                        i=int(sid)
                        model=r.get('model') or config.get('hardware_models',{}).get(str(i))
                        amps=None if model is None else current_a(model,r['current_raw'])
                        contact=e.get('contact',{}).get(str(i),{})
                        target=e['targets'][str(i)]
                        row=dict(timestamp_utc=e.get('timestamp_utc'),monotonic_s=e['monotonic_s'],
                            source=source,phase=e.get('phase'),safety_state=e.get('safety_state'),
                            cycle_s=e.get('cycle_s'),read_s=e.get('read_s'),motor_id=i,model=model,
                            mode=r['mode'],torque=r['torque'],goal_tick=target,actual_tick=r['position'],
                            error_tick=target-r['position'],current_raw=r['current_raw'],
                            current_signed_a=amps,current_abs_a=None if amps is None else abs(amps),
                            velocity_deg_s=None if model is None else r['velocity']*spec(model).velocity_unit_deg_s,
                            temperature_c=r.get('temperature_c'),voltage_v=r.get('input_voltage_raw',0)*.1,
                            contact=contact.get('detected'),effective_threshold_a=contact.get('effective_threshold_a'),
                            sync_sample_monotonic_s=sync.get('monotonic_s'))
                        row.update({k:json.dumps(sync[k]) if isinstance(sync.get(k),list) else sync.get(k) for k in SYNC_FIELDS})
                        row.update({k:e.get('external',{}).get(k) for k in EXTERNAL_FIELDS})
                        writer.writerow(row)
                elif kind in ('error','released','paused','resumed','segment_complete','contact','thread_reference'):
                    events.append(e)
    releases=[e for e in events if e['kind']=='released']
    summary=dict(data_source=source,samples=len(samples),sync_samples=len(series),events=events,
        malformed_jsonl_lines=parse_errors,hardware_test_performed=bool(source=='hardware' and series),
        hardware_feedback_acquired=bool(source=='hardware' and samples),
        nut_success_verified=False,external_measurements_present=any(
            any(e.get('external',{}).get(k) is not None for k in EXTERNAL_FIELDS) for e in samples),
        release_confirmed=bool(releases and releases[-1].get('mutated') and not releases[-1].get('failed')),
        max_abs_sync_error_mm=max((abs(e['e_sync_mm']) for e in series),default=None))
    (directory/'experiment_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    (directory/'experiment_report.md').write_text(
        '# 拧螺母运行记录\n\n'
        +f'数据来源：{source}；完整回读样本：{len(samples)}；同步样本：{len(series)}。\n\n'
        +'腕角为编码器反馈，三腿升程和TCP为固定接点假设下模型估计。没有独立验收结果时不判定螺母成功旋出。\n\n'
        +f'卸力回读确认：{summary["release_confirmed"]}；JSONL损坏行：{parse_errors}。\n\n'
        +'参数见 experiment_config.json；逐轴记录见 telemetry.csv；异常及暂停见原始JSONL和summary。\n',encoding='utf-8')
    if figures and samples:
        plot_experiment(directory,samples,series,source)
    return summary


def plot_experiment(directory,samples,series,source):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(directory)/'figures'
    out.mkdir(exist_ok=True)
    t0=samples[0]['monotonic_s']
    t=[e['monotonic_s']-t0 for e in samples]
    def plot(name, curves, ylabel):
        fig,ax=plt.subplots(figsize=(9,4))
        for x,y,label in curves:
            ax.plot(x,y,label=label,lw=1)
        ax.set(xlabel='Time (s)',ylabel=ylabel,title=f'{name} | source={source}')
        ax.legend(fontsize=7,ncol=3)
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(out/(name+'.png'),dpi=150)
        plt.close(fig)
    def amps(e,i):
        r=e['rows'][str(i)]
        return current_a(r['model'],r['current_raw']) if r.get('model') is not None else np.nan
    plot('claw_currents',[(t,[amps(e,i) for e in samples],f'ID{i}') for i in (10,11)],'Current (A)')
    plot('wrist_current',[(t,[amps(e,9) for e in samples],'ID9')],'Current (A)')
    plot('joint_follow_errors',[(t,[e['targets'][str(i)]-e['rows'][str(i)]['position'] for e in samples],f'ID{i}') for i in range(24)],'Error (tick)')
    plot('cycle_and_read',[(t,[e.get(k) for e in samples],k) for k in ('cycle_s','read_s')],'Duration (s)')
    fig,ax=plt.subplots(figsize=(9,5))
    values=np.array([[amps(e,i) for e in samples] for i in range(24)])
    im=ax.imshow(values,aspect='auto',origin='lower',extent=[t[0],max(t[-1],t[0]+.001),-.5,23.5])
    ax.set(xlabel='Time (s)',ylabel='Motor ID',title=f'Current feedback | source={source}')
    fig.colorbar(im,ax=ax,label='Signed current (A)')
    fig.tight_layout(); fig.savefig(out/'current_heatmap.png',dpi=150); plt.close(fig)
    if series:
        st=[e['monotonic_s']-t0 for e in series]
        plot('wrist_angles',[(st,[e[k] for e in series],k) for k in ('wrist_target_angle_deg','wrist_actual_angle_deg')],'Angle (deg)')
        curves=[(st,[e['theoretical_rise_mm'] for e in series],'Thread theory from wrist encoder')]
        curves += [(st,[e['support_estimated_rise_mm'][n] for e in series],f'L{k} model') for n,k in enumerate((1,3,4))]
        plot('thread_and_support_rise',curves,'Rise (mm)')
        plot('sync_error',[(st,[e['e_sync_mm'] for e in series],'Model sync error')],'Error (mm)')
        plot('tcp_errors',[(st,[e['tcp_error_mm'][n] for e in series],k) for n,k in enumerate(('X','Y','Z'))],'Model error (mm)')
        measured=[e for e in series if e.get('external',{}).get('body_actual_rise_mm') is not None]
        if measured:
            plot('external_vs_model',[( [e['monotonic_s']-t0 for e in measured],
                [e['external']['body_actual_rise_mm']-float(np.mean(e['support_estimated_rise_mm'])) for e in measured],
                'External - estimated')],'Error (mm)')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--no-figures',action='store_true')
    args=parser.parse_args()
    print(json.dumps(export_experiment(args.directory,figures=not args.no_figures),ensure_ascii=False))


if __name__=='__main__':
    main()
