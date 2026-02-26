# HAMMER 复现 - GPU 配置经验记录

## 环境信息
- **平台**: OpenStack Nova (KVM 虚拟机)
- **CPU**: AMD EPYC 9Y24 96-Core Processor
- **虚拟机**: c-kimiclaw-test (10.57.125.82)
- **实例 ID**: 000c699d-95a0-0000-0001-fc4f0b0d2ccf

## 问题描述
虚拟机内无法访问物理 GPU (RTX 5090)，因为 OpenStack 没有配置 GPU 透传。

## 尝试过的解决方案

### 方案1: 安装 NVIDIA 驱动 ✅
```bash
apt install -y nvidia-driver-590 nvidia-utils-590
```
**结果**: 驱动安装成功，但无法加载

### 方案2: 手动创建设备节点 ✅
```bash
mknod -m 666 /dev/nvidia0 c 195 0
mknod -m 666 /dev/nvidiactl c 195 255
```
**结果**: 设备节点创建成功

### 方案3: 加载内核模块 ❌
```bash
modprobe nvidia
```
**错误**: `modprobe: ERROR: could not insert 'nvidia': No such device`

**原因**: 虚拟机没有 PCI 透传权限，无法访问物理 GPU

## 根本原因
OpenStack 虚拟机默认没有配置 GPU 透传（PCI Passthrough）。需要：
1. 宿主机配置 IOMMU
2. 宿主机绑定 vfio-pci 驱动
3. OpenStack 配置 PCI 别名
4. 虚拟机规格添加 GPU 设备

## 可行的解决方案

### 方案A: OpenStack 配置 GPU 透传（推荐）

在宿主机上执行：

1. **启用 IOMMU**
```bash
# 编辑 /etc/default/grub
GRUB_CMDLINE_LINUX_DEFAULT="quiet intel_iommu=on iommu=pt"
# 或 AMD
GRUB_CMDLINE_LINUX_DEFAULT="quiet amd_iommu=on iommu=pt"

update-grub
reboot
```

2. **绑定 vfio-pci 驱动**
```bash
# 查找 GPU PCI 地址
lspci -nn | grep NVIDIA

# 绑定到 vfio-pci
echo "0000:01:00.0" > /sys/bus/pci/devices/0000:01:00.0/driver/unbind
echo "0000:01:00.1" > /sys/bus/pci/devices/0000:01:00.1/driver/unbind

modprobe vfio-pci
```

3. **OpenStack 配置**
```bash
# 编辑 /etc/nova/nova.conf
[pci]
passthrough_whitelist = {"address": "0000:01:00.0", "physical_network": null}
alias = {"name": "gpu_rtx5090", "product_id": "*", "vendor_id": "10de", "device_type": "type-PCI"}
```

4. **创建带 GPU 的虚拟机**
```bash
openstack flavor set --property "pci_passthrough:alias"="gpu_rtx5090:1" m1.large
```

### 方案B: 使用 NVIDIA vGPU
如果宿主机有 NVIDIA vGPU 许可证，可以配置 vGPU 而不是透传。

### 方案C: 在宿主机上直接运行
退出虚拟机，在物理机上直接执行训练任务。

## 当前状态
- ✅ Python 环境已配置
- ✅ PyTorch + CUDA 已安装
- ✅ HAMMER 代码已准备
- ❌ GPU 无法访问

## 下一步行动
需要 OpenStack 管理员在宿主机上配置 GPU 透传，或者提供物理机访问权限。

## 参考文档
- [OpenStack PCI Passthrough](https://docs.openstack.org/nova/latest/admin/pci-passthrough.html)
- [NVIDIA GPU 透传指南](https://docs.nvidia.com/grid/13.0/grid-vgpu-user-guide/index.html)
