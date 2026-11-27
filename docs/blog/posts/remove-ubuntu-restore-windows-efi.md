---
title: "双系统移除 Ubuntu 并还原 Windows EFI 分区"
date: 2026-11-27
draft: false
tags: ["Windows", "Ubuntu", "EFI", "GRUB", "双系统"]
categories: ["系统维护"]
---

## 背景

机器安装 Windows 与 Ubuntu 双系统，两者共用同一 EFI 分区，开机通过 GRUB 切换。目标为移除 Ubuntu，仅保留 Windows，并清理 EFI 分区中的 Ubuntu/GRUB 引导文件。

## 环境

- Windows 版本：DiskPart 10.0.26100.1150
- 磁盘 0：931 GB，单分区，类型显示为“未知”（Ubuntu 系统所在）
- 磁盘 1：953 GB，包含 300 MB“系统”分区（EFI）、16 MB 保留分区、953 GB 主要分区（Windows C 盘）
- EFI 分区位于磁盘 1 的分区 1

## 操作步骤

### 1. 以管理员身份打开命令提示符

在 Windows 搜索栏输入 `cmd`，右键选择“以管理员身份运行”。

### 2. 为 EFI 分区分配临时盘符

```cmd
diskpart
list disk
select disk 1
list partition
select partition 1
assign letter=Z
exit
```

执行后 EFI 分区被分配盘符 `Z`。

### 3. 检查 EFI 分区内容

```cmd
Z:
cd EFI
dir
```

输出显示 `Z:\EFI` 下存在 `Microsoft`、`Boot`、`ubuntu` 三个目录。

### 4. 删除 Ubuntu 引导目录

```cmd
rmdir /s /q Z:\EFI\ubuntu
```

### 5. 重建 Windows 引导文件

```cmd
bcdboot C:\Windows /s Z: /f UEFI
```

输出：

```text
已成功创建启动文件。
```

### 6. 移除临时盘符

```cmd
diskpart
select volume Z
remove letter=Z
exit
```

输出：

```text
DiskPart 成功地删除了驱动器号或装载点。
```

## 结果

EFI 分区中的 `ubuntu` 目录已删除，Windows 启动文件通过 `bcdboot` 重建，临时盘符 `Z` 已移除。重启后直接进入 Windows，不再出现 GRUB 菜单。