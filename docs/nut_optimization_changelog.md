# 拧螺母优化修改记录（2026-12-07）

## 保留

独立GUI入口、公共24台初始化、J1～J3模式3/J4和轮爪模式4、原MDH与坐标系、L2固定构型转腕及三腿抬升、先下蹲/空载升程再放工件、人工阶段确认、JSONL异步日志、故障后原卸力清理。未改共享初始化、串口协议、推车、二维轨迹、步态的业务逻辑。

## 本轮文件与职责

|文件|改动|
|---|---|
|nut_motion.py|扩展NutConfig；独立螺纹函数、SyncCoordinator、support_pose；NutHardware补充状态回读；空间接入路径和完整量化检查；ContactDetector动态基线；grip/establish_grip分阶段；tick普通暂停；prepare_reference/turn累积段；run逐次输出及最终退出记录。|
|nut_turn.py|沿用NutApp，增加标定文件工具、真实条件确认、分段/总角度、啮合长度、普通暂停/恢复；展示温压、有效接触阈值、保持区间、模型TCP及不可用传感器；GUI关闭等待线程结束。|
|nut_safety.py|逐型号单位与寄存器表；WholeBodyMonitor、SafetyMachine；独立Mode5Backend；ExternalMeasurements和P2研究接口。|
|nut_calibration.py|独立CalibrationSession采集API、七类工况、动态分箱、格式/工况/型号验证、空模板及离线分析CLI；从不自动执行正式任务。|
|nut_analysis.py|退出后的JSONL→CSV、配置/总结/报告、9类有数据才生成的图及可选外测误差图。|
|tests/test_nut_motion.py|专用离线/Mock/GUI回归，真实Bus构造被禁止。|
|matlab_sim/data/nut_calibration_template.json|schema 2待测配置，所有夹力/保持/保护实测项为null；不放Mock测量。|
|.gitignore|仅为上面的长期配置模板增加跟踪例外。|
|README.md|只更新拧螺母入口段，链接审核、操作、测试报告。|
|docs/nut_*.md|用户明确要求的审核、变更、操作及测试报告；字段/参数说明并入操作说明，避免重复文档。|

关键修复：接入中途下探、支持轮反向等量变化漏检、按原始阈值一半判断夹持、故障样本遗漏、卸力结果晚于日志关闭、GUI关闭早于线程退出、共同冻结无法有限纠偏、分段清零风险、过期反馈仍可能发目标。全部修复仅获得软件验证，真实效果待试验。

新增参数的默认值、单位、范围和来源详见操作说明参数表。没有提高历史试夹电流，没有写EEPROM Current Limit。模式5只提供隔离台架配置API，正式初始化仍拒绝5；本轮没有使能或实测限流。正式自动夹持只有标定/模式/工况证据齐全才开放。受限试验仍需手工确认。

本轮期间发现三个已有修改文件发生外部变化；未回滚。旧套件失败单独列出，不据此声称共享任务回归全通过。
