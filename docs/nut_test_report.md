# 拧螺母优化测试报告（2026-12-07）

## 新增离线与Mock检查

命令：`python -B -X utf8 -m unittest discover -s tests -p test_nut_motion.py -v`。

最终结果：**45项通过，0失败，0错误，0跳过**；本机用时15.304 s。GUI实际创建隐藏Tk窗口验证按钮/关闭事件，未跳过。测试套件禁止构造真实`initialize_robot.Bus`，所有设备响应均为注入Mock。原始输出：`matlab_sim/output/nut_optimization/nut_tests.txt`。最终文件哈希与检查汇总：`final_verification.json`。

|检查组|覆盖及结论|
|---|---|
|GeometryTests（7）|4.5 mm导程六种角度、正负方向、空间轴公式、多圈/有符号位置、参数及执行确认、完整下蹲/接入/升程、量化小升程、硬限位、三支撑点姿态及退化拒绝|
|ContactTests（5）|单侧/双侧接触、空载电流波动、运动/误差条件、闭合终点排除、断续反馈清窗、动态有效阈值和覆盖域拒绝|
|MonitorTests（6）|24轴完整反馈、重复/过期包、力矩/模式/方向/报警/看门狗/偏移/温压/限位/过流、支撑轮反向等量变化、持续过流、冻结设备时钟|
|SyncTests（4）|腕部停滞不无限抬升、支撑滞后有限纠偏、无法恢复的超时、可恢复状态、过大误差/周期拒绝、正常腕速加速度和轴向速度/步长|
|ModeAndCalibrationTests（8）|逐型号电流符号/单位、Profile单位、未知型号拒绝、公共3/4模式契约、模式5只预览/卸力配置/不写38或64/参考跳变拒绝、空模板不放行正式夹持、动态分箱、无外部传感器不补造值、P2接口禁用与约束秩检查|
|ControlTests（10）|GUI停止请求阻止读写、过期反馈/限位拒发、夹持丢失及故障样本保留、普通暂停/恢复参考、故障不可恢复、通信失败清理日志、连续两段5°不清零、双侧闭合与稳定受限夹持完整流程、单侧超时不转腕、受限建立不自动加紧|
|ArtifactAndGuiTests（5）|独立Mock采集最终目标/释放/元数据、无实际限流证据拒绝带载、正式工况不跨模式套用、24行CSV与9类图/不宣称成功、GUI关闭等待线程与按钮状态|

以上用例合计45；参数化子场景多于45，不另膨胀测试计数。通信/过流测试只验证软件路径，不能推断真实总线时序或瞬时限流能力。模式5测试不使能力矩，也没有实机测得电流。

## 离线运动学与量化检查

在共享MDH、零位、可用的2026-10-24本地硬限位历史快照下预检：下蹲201点、空间接入301点、完整4.5 mm升程361点，连续逆解、关节余量及轮爪地面包络通过。若机器没有该被忽略的历史快照，测试夹具退回明确的Mock单圈范围，不能视为核对当前硬限位；正式入口始终采用当次回读。

示例输入：机身原点名义高393.802174 mm，夹点离地18 mm，夹点低于轮心45 mm（**测试假设，未实测**），下方包络60 mm。搜索得到L2 [0,−30,30,0]°、XY=[301.338666,221.835566] mm。量化路径误差峰值0.452648 mm，保留0.6 mm模型容差；人为设0.1 mm会拒绝路径。结果见`kinematics_result.json`。

发现并修复原关节角插值在接入中途下探的问题；现用空间轮心路径IK，未放宽地面保护。全360°进行几何/限位预检；闭环Mock连续段检查为5°+5°，未将其夸大成真实360°负载试验。小角升程低于量化误差时记录提示，不能用本次编码器检查验收微小真实升程。

## 既有轨迹套件回归

命令：`python -B -m unittest discover -s tests -p test_path_motion.py`。

执行88项：80通过、4失败、3错误、1跳过，用时55.327 s。**全项目回归没有全部通过。** 本轮没有修改该测试文件或共享任务代码；运行期间现有推车、几何和测试文件另有外部更改，不能据此断言所有失败都是历史缺陷，也不能把它们归因于新的拧螺母模块。

|结果|用例|直接原因|
|---|---|---|
|错误|CartOpeningPhaseTests.test_five_degree_boundary_and_gait_independence|SimpleNamespace测试stage缺geometry_config；cart_motion.check读取该字段|
|错误|CartOpeningPhaseTests.test_only_l2_can_open_120_degrees|同上|
|错误|HardwareTests.test_reuses_initialization_no_post_init_torque_or_mode_reset|旧FakeBus没有当前组读所需routes接口|
|失败|ControllerTests.test_alignment_keeps_wheels_still_and_stop_releases|Mock回读缺input_voltage_raw，控制器退出后等待running超时|
|失败|ControllerTests.test_motion_hold_pause_and_failure_cleanup|同上|
|失败|PlanningTests.test_curve_tangency_continuity_and_limits|路径二阶差分0.26106超过断言0.01745|
|失败|PlanningTests.test_multiturn_wheels_keep_exact_phase_and_j123|测试所要求的轮角单调性不成立，44006<44116|

前三类涉及旧Mock与当前接口不一致，两个规划断言还需在当前推车/轨迹任务范围内独立复核。未为通过测试改共享代码、删断言或调宽限位。

## 静态与变更范围检查

nut_motion/nut_turn/nut_safety/nut_calibration/nut_analysis均通过AST解析与导入检查。公共初始化、path_motion和cart_push的最终SHA256与首次快照相同。cart_motion、cart_geometry和旧测试SHA256不同，且工具写入记录没有触碰它们；保留外部修改。README只替换拧螺母入口段。所有临时验证与实验输出放matlab_sim/output，未提交或合并Git。

## 未验证项目

真实24台身份/固件和限位、方向/多圈分支、全圈线束及碰撞净空、夹点同轴、瞬时电流限制、塑料变形和夹力、三腿稳定支撑及地面滑移、真实工件角度/升程、机身姿态、真实通信最坏时序、异常卸力后的机械稳定性，均待实机验证。没有实际IMU/视觉/力传感器证据，不把Mock数据并入实测标定，不给出实际成功旋出结论。
