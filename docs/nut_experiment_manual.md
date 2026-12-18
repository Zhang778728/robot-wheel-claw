# 拧螺母实验操作与数据说明（2026-12-07）

## 当前可用范围

本轮交付已经过离线运动学、Mock控制和GUI检查；没有运行真实机器人。启动 `python -B nut_turn.py` 只打开窗口；点击公共初始化后才连接并运动。默认串口COM8，默认波特率1,000,000，可用 `--port` / `--baud` 指定。正式任务仍为3/4模式。不要将“已有软件功能”理解为已经验证实物夹力、限流或整机稳定性。

模型夹持方案保持不变：初始化→四腿下蹲→L2接入竖直轴→三腿空载升降检查→放入并固定工件→双侧接触与稳定验证→人工确认每段→保持→承托后退出。工件顶部23 mm、厚10 mm给出底部13 mm、中点18 mm。**仍须测量轮心到实际夹点沿轴距离**，这不能用螺母厚度代替。

默认导程4.5 mm/rev、腕速上限12°/s、分段角及总角均360°，默认仍是有手工确认的受限试验。先把分段角/总角改为5°或10°才能执行单段小角度测试；例如分段5°、总角30°会有六次人工确认，始终沿用首次夹持的螺纹参考。旋松方向默认原项目编码器负向；真实反转未开放，结束不反转、不强制松爪、不返回初始化。

|旋松角|理论升程 mm|
|---|---|
|5°|0.0625|
|10°|0.125|
|30°|0.375|
|90°|1.125|
|180°|2.25|
|360°|4.5|

## 在启动实机之前要补齐的测量

1. 初始化后机身模型原点离地高度；轮心—夹点轴向距离、径向偏心；实际开度/全圈下方包络；夹具和线束净空。预检优先寻找L2 [0,−30,30]°，候选XY≈[301.339,221.836] mm，但本次窗口计算的XY才用于摆件。地面基准是初始化原点投影，+X前、+Y左；实际支撑调整有漂移时必须重新对齐固定标记。
2. 实际导程、旋松方向、剩余有效啮合长度。总升程加余量不能超过该长度。4.5 mm/圈是用户测量值，本程序仍要求确认；软件默认1 mm啮合余量不代表真实脱扣边界。
3. 两爪实际方向、多圈分支和开合范围；J4负向是否俯视逆时针；全圈旋转时爪口是否改变、线束是否缠绕。历史轮爪文件仍有未确认标志，必须做独立空载验证。
4. 两侧静态/动态空载电流、接触增量、保持电流区间及负载保护，J4空载/带载电流，全身各关节允许负载。若启用实际夹持力上限，需要独立测力映射及有效在线测力源。
5. 模式5的实际限流、模式切换后的坐标及上力行为。当前没有任何此类实测证据；正式任务不会自动改成模式5。
6. 三腿支撑时机身横移、倾斜、轮滚动/滑动；俯视爪/上件/下件角度，侧视爪与上件高度，卸载后塑料翼残余变形及重复性。

## 独立电流标定

文件工具可以现在运行，不接触硬件：

```powershell
python -B nut_calibration.py --template matlab_sim/output/nut_calibration/pending_001
python -B nut_calibration.py --analyze matlab_sim/output/nut_calibration/pending_001/raw_current_data.csv
```

GUI“电流标定文件工具”提供相同功能，在控制线程运行期间禁用。没有真实数据时输出带表头的空CSV、待测JSON、零样本总结；不生成实验曲线或伪夹力。静态长期配置模板位于 `matlab_sim/data/nut_calibration_template.json`。

真实采集使用独立API `nut_calibration.CalibrationSession(io, anchors, output, conditions)`，`io`必须由操作者通过公共初始化建立、完成读回确认。此API不会启动NutController，也不自行打开串口。它的`segment(condition, goals, seconds=..., acknowledged=True, annotation=...)`每段都要求显式确认、实测tick范围和各轴中止电流。`annotation`可为人工记录字典，也可为 `(motor_id, row, monotonic_s) -> dict` 回调，用于逐样本接触标记、独立测力及观察记录。完成后`close()`先调用硬件退出、确认结果，再离线分析；异常段也沿用卸力，故全过程需要机械承托。调用方必须持续管理会话，不能采一段后放任带电设备无人监测；本次没有交付自动上力的采集CLI。

|condition|允许对象/动作|限制|
|---|---|---|
|static_unloaded|ID10、11静止采集|不同开度通过独立动态空载段到达；本段不动|
|dynamic_open / dynamic_close|两爪开/合|方向与目标一致；五次平滑曲线峰速≤1.374°/s；只在已验证tick域|
|contact_trial|独立低负载试夹|需限流实测证据；跟随>12 tick或电流达到阈值立即停止，不持续堵转|
|wrist_unloaded|ID9空载小段旋转|单段≤10°，峰速≤1.374°/s|
|wrist_unthreaded|夹持未啮合工件的腕部小段|同上，额外要求已验证实际限流|
|wrist_threaded|啮合工况被动采集|禁止此单轴API独立转腕；带轴向联动的动态啮合数据由正式控制JSONL采集、分析|

独立段只允许1～60 s，所有动作仍受全24台监测。ID10/11采集中止值不得大于0.20 A，ID9不得大于0.30 A，不通过故意堵转测最大电流。遇到接触停止后由操作者审核记录，不能自动反复试夹。空载电流按ID、相对角5°箱、速度幅值0.5°/s箱和方向统计；至少5个样本才可查询，箱外不外推。应覆盖接触时的低速/停滞区域，缺覆盖会拒绝正式合爪。

输出含`conditions.json`、`raw_current_data.csv`、`current_baseline.json`、`calibration_summary.json`、`calibration_report.md`。有数据才生成电流—时间/角度/速度三图，各图分别叠加两爪与J4各工况；包含左右/工况对比。人工接触标记产生首次接触角/电流和双侧时间差；未提供则为null。电流统计不能自动变成N。采集版本/时间来自conditions，分析时间独立记录；元数据缺失不会补造采集日期。

## 参数状态与可选模式5

schema_version=2，`status`为pending、calibrated_unvalidated、validated。CSV分析只会得到前两种，**绝不自动认证validated**。正式夹持配置必须有真实source=hardware、采集时间、软件哈希、验证证据、全部24台同型号的已验证负载阈值、两侧保持区间和限流证据、动态基线，且模式表、姿态/开度/导程/腕速均覆盖本次工况。不能将模式5标定文件直接用于仍处于模式4的正式任务。

每个motor条目：`contact_delta_a`为相对基线增量；`hold_min_a/hold_target_a/hold_max_a`为保持带；`normal_a/sustained_a/peak_a`为正常、持续、峰值阈值；`sustained_s`为持续过流时长；`force_map/max_force_n`为测力证据与上限；`current_limit_verified`必须有对应条件证据。null=待测。normal是工作参考，达到sustained持续指定时间或peak立即触发软件退出。未标定支撑关节仅有读回设备电气上限保护，不能视作允许机械力矩。

可选接口 `nut_safety.Mode5Backend.configure` 默认dry_run，只接受ID9/10/11。要求24台卸力、停稳、看门狗清理、无报警、无工件并机械承托及人工确认；不接受承重/夹持中切模式。真正配置时只写11/102/108/112/116，先读现有Current Limit，Goal Current向下量化到不超过给定值；不改38，不上力，不自动恢复模式。任何模式/坐标/Offset异常停止，不自动换圈。需人工复核PID、Profile、Goal Current和后续上力坐标，独立测得电流响应后才能评估整合；目前公共初始化对模式5不兼容，正式入口仍3/4。Mock只检查命令顺序，不证明物理限流。

## 受限试验顺序

1. 建立可靠机械承托，清空运动范围，确认人工急停与设备保护有效。公共初始化本身会运动；先完成该初始化的独立验证。
2. 录入必填实测几何、有效啮合长度，勾选导程/方向/受限试验确认，再预检。若电流、路径、量化或限位检查失败，解决原因，不放宽阈值强行通过。
3. 不放工件，按GUI分步完成下蹲、L2空间接入和本次总升程的空载往返检查。对照固定标记确认三腿支撑、滚动及倾斜；不通过就退出调整。
4. 放入固定下件，按本次XY和18 mm候选夹点对准两翼。闭合过程中分别检测，单侧最多等待4 s；双侧接触后人工确认受限预紧，再验证稳定至少1 s。试验模式不自动持续加紧。
5. 首次建议设置5°或10°、低腕速，在已有包络/负载验证范围内试转。人工观察后继续下一段；需要改变设置或从新的啮合起点开始时，先按退出流程结束，不在夹持中重新定义零点。
6. 普通暂停按钮：停止进度，取消未走完关节目标，保持当前支撑及已有有限夹持预紧，继续读回；恢复目标距离必须≤12 tick，不补暂停期间进度。它不是无限期支撑，人工等待/暂停默认120 s超时后沿用保护退出。
7. Esc/结束/关闭窗口是停止并退出卸力；过流、通信丢失、夹持失稳等也沿用原卸力策略。**进入实机前必须有承托，不能依赖三腿在程序退出后继续保力。** GUI保持到线程及收尾完成；未确认ID不能解释为已经卸力。
8. 结束时不会自动松爪、反转或强制归位。完成机械承托、核对工件后再结束。三次重复必须恢复相同起始啮合位置，保存独立外部测量证据。

当前0.08 A接触、0.20 A两爪中止、0.30 A腕部中止都没有实测夹力依据，仅是原历史参考；试验模式不可上调。模式4的软件检测无法限制两采样间瞬时峰值。正式夹持未完成标定前不可开放。

## 同步、量化与测量边界

`h_theory=L*theta_wrist_actual/360`，腕角为未取模的累计编码器变化；只有不打滑时才可作为工件角估计。支撑目标采用有限前馈/补偿和速度、加速度、每步位移限制，腕部滞后限制抬升，支撑滞后冻结腕进度并允许有限纠偏，3 s未恢复中止。轴向指令可在补偿范围内回调，但腕部不自动反转。拒绝超过12 tick跟随预算的候选，并回滚内部进度；保护性冻结不保证机械加速度连续。

三支撑点配准估计机身R/t，在首次夹持的统一参考系中计算TCP XYZ及J4轴偏差。轴偏差>1°、支撑升程差/横移/拟合残差越容差、TCP三向误差或同步误差>2倍容差退出。编码器估计不是实际机身位移；轮地滑移、结构变形和间隙无法仅由此证明。

离线示例（夹点低于轮心45 mm仅为测试输入）完整路径量化误差峰值约0.45265 mm。保留0.6 mm模型容差，既没有证据收紧到0.1 mm，也不能将0.6 mm当工件验收精度。5°、10°、30°理论升程均可能小于此误差，需更高精度外部测量；软件会显示本次路径对应提示。未知啮合、已脱扣、底部压紧、爪打滑时理想螺纹公式不再可靠。

## NutConfig参数表

下表范围都是软件输入/试验预算，不是实机安全边界。默认值未写入的测量项不得用测试夹具值代替。GUI展示常用项，其余由任务配置传入；完整参数快照写入每次experiment_config.json。

|字段|默认|单位与含义|适用范围、来源|
|---|---|---|---|
|`body_height_mm`|必填|mm；初始化模型原点离地高|200～600；必填实测|
|`grip_drop_mm`|必填|mm；轮心到夹点向下轴向距|0～150；必填实测；受地面净空联合检查|
|`contact_left_a`|0.08|A；ID10接触参考|0<值<中止值；历史0.08，试验不可上调|
|`contact_right_a`|0.08|A；ID11接触参考|同左；分别标定|
|`max_left_a`|0.2|A；ID10软件中止|试验≤0.20；历史待验证|
|`max_right_a`|0.2|A；ID11软件中止|试验≤0.20；历史待验证|
|`max_wrist_a`|0.3|A；ID9软件中止|试验≤0.30；历史待验证|
|`grip_height_mm`|18.0|mm；地面夹点高度|13<值<23；由顶部/厚度得中点候选18，仍核对侧翼夹持高度|
|`swept_down_mm`|60.0|mm；轮心下方最大包络|0<值≤150；共享轮半径初值60，需实测全圈；终点地面间隙≥1|
|`lead_mm`|4.5|mm/rev；实际导程|0.01～20；用户实测4.5，需确认|
|`angle_deg`|360.0|degree；每段旋松角|5/10/30/90/180/360；实验设定|
|`speed_deg_s`|12.0|degree/s；腕速上限|1～18；试验设定；须与初始化前值一致|
|`opening_deg`|80.0|degree；两侧总开度|10～120；历史姿态初值，需实物范围验证|
|`opening_rotation_deg`|0.0|degree；开口相位转角|−90～90；需对应标定工况|
|`sync_tolerance_mm`|0.6|mm；模型同步容差|0.1～1；原0.6保留，必须高于本次预检量化误差|
|`total_angle_deg`|360.0|degree；累计总行程|段角≤总角≤360；实验设定|
|`rotation_sign`|-1|±1；旋松时编码器方向|离线支持±1；实机入口仅−1且人工验证|
|`lead_confirmed`|False|bool；实测导程确认|操作者证据，不自动设真|
|`direction_confirmed`|False|bool；空载方向确认|操作者证据，不自动设真|
|`remaining_engagement_mm`|0.0|mm；剩余有效啮合长|0～1000；0表示待测；执行要求≥总升程+余量|
|`engagement_reserve_mm`|1.0|mm；保留啮合余量|0.1～10；软件试验预算，非实物脱扣界限|
|`trial_mode`|True|bool；受限人工试验|True保留历史电流上限，False必须真实已验证配置|
|`trial_confirmed`|False|bool；受限试夹确认|缺标定不等于自动夹持许可|
|`calibration_path`|''|路径；schema 2 JSON|空串=无标定；正式模式必填|
|`contact_delta_a`|0.02|A；试验相对基线增量|0.001～0.05；原0.02待测；正式使用逐轴标定值|
|`contact_duration_s`|0.5|s；连续接触证据窗口|0.3～2；原0.5软件判据，需实物验证|
|`contact_stall_ticks`|3|tick；接触窗口内位置跨度|1～3；原3软件判据|
|`single_contact_timeout_s`|4.0|s；单侧接触等待|0.5～4；上限保留历史4|
|`grip_stable_s`|1.0|s；保持带内稳定时间|1～5；新增保守试验预算|
|`hold_timeout_s`|120.0|s；每次人工等待/暂停上限|5～120；新增超时保护，非允许持续负载认证|
|`wrist_accel_deg_s2`|6.0|degree/s²；正常主机腕角加速度|0.1～6；新增规划预算|
|`axial_speed_mm_s`|0.15|mm/s；模型升程指令速度|0.001～0.225；默认0.15对应4.5×12/360|
|`axial_accel_mm_s2`|0.1|mm/s²；主机升程速度变化限幅|0.001～0.2；新增试验预算|
|`axial_step_mm`|0.01|mm；每周期最大升程变化|0.0001～0.01；新增试验预算，非编码器分辨率|
|`correction_limit_mm`|0.2|mm；同步反馈补偿幅值|0～0.2；新增有限纠偏预算|
|`correction_timeout_s`|3.0|s；连续纠偏失败上限|0.5～3；超限中止，不无限等候|

附加控制常量：周期50 ms；单周期完整回读≤300 ms、配置缓存≤2.5 s、主机周期≤750 ms、界面心跳≤2 s；跟随硬中止48 tick、正常推进8 tick、候选领先12 tick；支撑轮单侧8/相位和16 tick；夹持漂移8 tick、低保持电流持续0.5 s；正式夹持建立最多追加8 tick、每0.2 s最多1 tick、总建立超时10 s。这些均是代码级预算，须实测时序/载荷复核。设备温压上下界来自当次读回，不猜统一安全阈值。

## 实验日志与CSV字段

正式目录 `matlab_sim/output/nut_turn/{hardware|mock}_<唯一时间编号>/`；Mock绝不写入标定模板，真实控制拒绝source=mock标定。每次保存：experiment_config.json（版本、模式、型号/初始寄存器、NutConfig、标定快照、量化及保护策略）；raw_log.jsonl（追加原始证据）；telemetry.csv（每完整样本24行）；experiment_summary.json、experiment_report.md；有对应数据才生成figures/。

|原始JSONL事件/字段|解释|
|---|---|
|sample：timestamp_utc / monotonic_s|UTC墙钟用于归档；单调时间用于控制，秒|
|phase / safety_state|动作阶段和状态机，不以窗口文本推断安全状态|
|cycle_s / read_s / previous_send_s / communication_timing|实际控制间隔、完整读耗时、上一发耗时及分端口时序；首周期可null|
|targets / rows|全部24轴原始tick目标/实际，含电流、速度、模式、力矩、报警、温压、时钟/序号及配置年龄；故障完整样本先写日志再中止|
|contact_baseline / contact / grip_stable|静态基线、逐侧有效阈值及来源、位置/时间、电流、双侧接触时间差和保持带；不等于力值|
|thread_reference|一次性腕零点、各轴参考、夹点原点、量化误差；连续段不重建|
|sync：wrist_target_angle_deg / wrist_actual_angle_deg|累计指令角/编码器角，degree，不取模|
|theoretical_rise_mm / support_target_rise_mm|实际腕角对应螺纹理想升程 / 升程指令|
|support_estimated_rise_mm|L1、L3、L4各自模型升程三元数组，mm|
|tcp_estimated_position_mm / tcp_error_mm|首次夹持参考系内TCP模型XYZ/相对螺纹理想位置误差，mm|
|body_estimated_translation_mm / body_estimated_rotation|三支撑点配准估计t/R；固定地面接点假设|
|e_sync_mm / support_spread_mm / axis_error_deg|平均模型升程−腕角理论升程、三腿升程极差、J4轴偏差|
|sync_state / correction_mm|advance/correct；有限轴向补偿；不能代表真实受力柔顺|
|external|source、monotonic_s、valid及独立传感器值；缺失/过期为空，不用模型填充|
|paused / resumed / error|原因、阶段、时间，异常另有fault_code及traceback|
|released|failed未确认ID、mutated是否曾写设备、状态；在日志关闭前写入|

CSV转换：`motor_id/model/mode/torque`保留身份状态；`goal_tick/actual_tick/error_tick`，误差定义目标−实际；`current_raw/current_signed_a/current_abs_a`；`velocity_deg_s/temperature_c/voltage_v`；`contact/effective_threshold_a`；同步及外部字段同上。数组用JSON字符串写入单元格。`sync_sample_monotonic_s`明确所附同步计算的时间：CSV附最近已产生的同步记录，不能当同一时刻无延迟传感器融合。无值为空白，JSON为null。

外部字段：`nut_actual_angle_deg`、`body_actual_rise_mm`、`nut_actual_rise_mm`、`roll_deg/pitch_deg/yaw_deg`、`grip_force_n`。当前项目未发现有效IMU通道，默认均不可用；可注入带source和单调时间戳的提供者，超过300 ms或valid=false无效。启用已标定测力上限后，丢失测力或越界也停止。其余外部量用于记录/比较，自动姿态及视觉滑移闭环尚未接入。

分析命令（不访问设备）：

```powershell
python -B nut_analysis.py matlab_sim/output/nut_turn/<本次目录>
```

图：双爪电流、腕电流、腕目标/实际角、理论/三腿模型升程、同步误差、TCP XYZ误差、24轴电流热力图、24轴跟随误差、周期/读耗时；存在外部位移才有外测−模型图。没有同步记录时不画四张同步曲线，没有样本不画空实验图。损坏JSONL行记录行号。报告默认`nut_success_verified=false`，模型完成不自动判定工件成功。

## 后续研究接口与已知限制

`estimated_joint_torque`只有提供标定torque_model才返回估计；`constrained_wrench`要求已验证及明确任务约束基，检查J转置乘约束后的可辨识性，拒绝四关节任意六维力伪逆；`compliant_height`默认零补偿，非零必须显式验证且不越界；`whole_body_candidate`只返回研究候选，正式控制不调用。没有实现MPC、RL、完整动力学优化、自动调大电流、无标定力控或无传感器IMU。

离线测试不包括总线实时时序、硬件峰值电流、真实滑移/夹力/整机稳定性。跨关节同步写不意味着同步到达；主机异常退出仍可能来不及取消旧目标。必须依赖经过验证的设备保护、急停和机械承托，而不能把软件暂停当故障时的独立支撑保障。
