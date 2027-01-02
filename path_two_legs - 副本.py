"""L4单腿实机手绘诊断入口；复用画布、控制器和公共初始化。"""
import argparse

from initialize_robot import DEFAULT_PORT
from path_canvas import launch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default=DEFAULT_PORT, help='默认COM8，复用公共串口配置')
    parser.add_argument('--baud', type=int, default=1000000, help='默认1 Mbps；须与所选6个舵机的实际波特率一致，不自动修改舵机波特率')
    args = parser.parse_args()
    # 固定只操作L4；打开窗口不连接设备，点击初始化才开始实机动作。
    launch(port=args.port, baud=args.baud, legs=('L4',), speed_limit=10.0)


if __name__ == '__main__':
    main()
