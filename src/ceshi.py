import torch
import sys

def check_pytorch_version():
    version = torch.__version__
    print(f"PyTorch 版本: {version}")

def check_cuda():
    if torch.cuda.is_available():
        cuda_version = torch.version.cuda
        num_gpus = torch.cuda.device_count()
        current_device = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(current_device)
        print("CUDA 可用")
        print(f"CUDA 版本: {cuda_version}")
        print(f"可用 GPU 数量: {num_gpus}")
        print(f"当前设备: {current_device} - {device_name}")
    else:
        print("CUDA 不可用（未检测到 NVIDIA GPU 或未安装 CUDA）")

def test_tensor_operations():
    print("\n执行简单的张量操作:")
    # 创建一个随机张量
    x = torch.randn(3, 3)
    print(f"张量 x:\n{x}")

    # 进行一些数学运算
    y = torch.ones(3, 3)
    print(f"张量 y (ones):\n{y}")

    z = x + y
    print(f"z = x + y:\n{z}")

    # 矩阵乘法
    w = torch.mm(x, y)
    print(f"w = x * y (矩阵乘法):\n{w}")

    # 检查 GPU 是否可用并移动张量
    if torch.cuda.is_available():
        x_gpu = x.to('cuda')
        y_gpu = y.to('cuda')
        z_gpu = x_gpu + y_gpu
        print(f"z_gpu (在 GPU 上):\n{z_gpu}")
    else:
        print("GPU 不可用，无法将张量移动到 GPU。")

def main():
    print("验证 PyTorch 安装...\n")
    check_pytorch_version()
    check_cuda()
    test_tensor_operations()
    print("\nPyTorch 安装验证完成。")

if __name__ == "__main__":
    main()