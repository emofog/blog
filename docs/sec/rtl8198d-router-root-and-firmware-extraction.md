---
date: 2026-11-29
draft: false
title: '从零到 Root：一台运营商定制路由器（RTL8198D）的免拆破解与固件提取实录'
tags: [路由器, 安全研究, 固件提取, Realtek]
categories: [网络安全]
---

# 从零到 Root：一台运营商定制路由器（RTL8198D）的免拆破解与固件提取实录

> **TL;DR**：本文记录了对一台某运营商定制、Realtek RTL8198D 方案的 Wi-Fi 6 路由器（AX1800）进行免拆破解的全过程。通过 Realtek SDK 遗留的 `formTelnet` 调试接口 + IP 会话鉴权特性唤醒 telnet，使用出厂默认凭据取得 root shell，再借助裁剪版 busybox 中残存的 `cat` 与 `tftp` 将内核与 rootfs 完整提取并解包。全文不含任何破坏性写操作，仅做只读提取。
>
> **脱敏说明**：文中 Web 管理密码以 `<WEB_PASS>` 代替（即机身铭牌密码）；MAC 地址、本机用户名与目录路径已打码；`192.168.10.x` 为内网示例地址。`admin/system` 为该平台出厂默认 telnet 凭据（公开信息），予以保留以便复现。

---

## 0. 免责声明

本文所有操作仅针对**作者本人合法拥有**的设备，目的为安全研究与固件备份。请勿将文中方法用于任何你不拥有或未获授权的设备。破解、刷写固件存在变砖风险，请自行评估并承担后果。备份永远是第一步。

---

## 1. 目标与硬件平台

目标机型为运营商定制的 AX1800 Wi-Fi 6 路由器（Realtek「螃蟹」方案）。综合公开拆机资料与实机 telnet 回显，硬件画像如下：

| 部件 | 型号 / 规格 |
|---|---|
| SoC | Realtek **RTL8198D**，双核 900MHz，MIPS interAptiv（2 核 4 线程），大端序 |
| 内存 | DDR3 256MB |
| 闪存 | SPI NAND 128MB（FORESEE `FS35ND01G-S1Y2`，WSON-8 封装，2K+64B/页，128KiB/块，on-die ECC） |
| Web 服务器 | Boa HTTPd 0.93.15（Realtek SDK 标配） |

闪存分区布局（`cat /proc/mtd` 实机回显）：

```
mtd0: 000c0000  "boot"        # U-Boot，768KiB
mtd1: 00020000  "env"         # U-Boot 环境变量
mtd2: 00020000  "env2"        # 冗余环境变量
mtd3: 07c80000  "ubi_device"  # UBI 容器，内含双系统槽
  ├─ ubi_Config  # 运行时配置
  ├─ ubi_k0 / ubi_r0   # Slot 0：原厂内核 / rootfs（当前启动槽）
  ├─ ubi_k1 / ubi_r1   # Slot 1：备用槽（魔改目标）
  └─ ubi_app     # 可写应用卷
```

`cat /proc/cmdline` 中 `root=31:6` 表明当前从 `ubi_r0`（Slot 0）启动，`console=ttyS0,115200` 印证了串口波特率。

---

## 2. 侦察：只有一扇门的房子

网线直连 LAN 口，DHCP 拿到 `192.168.10.2`，网关 `192.168.10.1`，DNS 后缀 `operator.wifi`（运营商定制固件的典型指纹）。

全端口扫描结果干净得反常：

```
$ nmap -sV -p- 192.168.10.1
Not shown: 65534 closed ports
PORT   STATE SERVICE VERSION
80/tcp open  http    Boa HTTPd 0.93.15
```

**只有 80 端口开着。** telnet(23/2356)、SSH(22)、TR-069(7547) 全部关闭。但 `Boa 0.93.15` 这个指纹极其重要——它是 Realtek rtl819x SDK 的标配 Web 服务器，意味着 `/boaform/admin/formXXX` 这一整套表单处理接口大概率存在。

---

## 3. 突破口：formTelnet 与 IP 会话鉴权

Realtek SDK 的 Boa 内置一个用于工厂调试的表单处理器 `formTelnet`，作用是拉起 telnetd。它的参数是 `enable=1`，可以直接在浏览器地址栏访问：

```
http://192.168.10.1/boaform/admin/formTelnet?enable=1
```

**接口存在，但要求鉴权。** 这里踩到一个关键认知：该 SDK 的会话**不靠 Cookie，而靠客户端 IP**。浏览器登录 Web 后，服务器把来源 IP 标记为已登录；此后同一 IP 发出的任何请求都被视为已认证。

于是正确姿势是：

1. 浏览器用铭牌账号 `admin / <WEB_PASS>` 登录 Web（保持会话）；
2. 在同一个浏览器里访问上面的地址；
3. 复测端口：

```
Test-NetConnection 192.168.10.1 -Port 2356   →  TcpTestSucceeded : True
```

**telnetd 已在工厂端口 2356 上监听。**（注意 PuTTY 连接类型必须选 Telnet 而非默认的 SSH，否则会报 "garbled on decryption"。）

---

## 4. 拿下 Shell

telnet 登录凭据并非 Web 密码，而是该平台的**出厂默认凭据** `admin / system`（同方案社区工具的凭据库可佐证）。登录后即为 root：

```
# cat /proc/cpuinfo
system type : Formosa
machine     : rtk,8198d
cpu model   : MIPS interAptiv (multi) V2.0
```

至此免拆取得 root shell，全程未动烙铁。

---

## 5. 提取固件：与裁剪版 busybox 斗智斗勇

运营商把 busybox 裁得极狠：`which`、`head`、`dd`、`httpd`、独立 `nc` 全部不存在。可用 applet 里残存的关键工具是 `cat`、`tar`、`gzip`、`md5sum`、`tftp`，以及一个**极简版 `nc`**（仅支持 `-l`/`-p`，无 `-w`）。

### 5.1 用 cat 代替 dd 做 dump

```sh
cat /dev/mtd0 > /tmp/mtd0_boot.bin     # 字符设备被驱动拦截，得 0 字节（放弃，U-Boot 非必需）
cat /dev/mtd1 > /tmp/mtd1_env.bin      # 131072
cat /dev/mtd2 > /tmp/mtd2_env2.bin     # 131072
cat /dev/mtd5 > /tmp/ubi_k0_kernel.bin # 10539008
cat /dev/mtd6 > /tmp/ubi_r0_rootfs.bin # 26284032  ← 核心目标
```

### 5.2 用 tftp 推回电脑

极简 `nc` 发完不干净断连，改走 TFTP（协议自带传输结束信号，最稳）。电脑端起一个 tftpy 服务器（高位端口避开低端口限制）：

```powershell
uv run --with tftpy tftp_server.py   # tftpy.TftpServer('.').listen('0.0.0.0',6969)
```

路由器端逐个推送：

```sh
busybox tftp -p -l /tmp/ubi_r0_rootfs.bin -r ubi_r0_rootfs.bin 192.168.10.2 6969
```

25MB 约数十秒传完，进度条 100%。至此 `env`、`env2`、`kernel`、`rootfs` 四个核心镜像安全落地。

> **经验**：`/dev/mtdX`（字符设备）可能被 NAND 驱动限制直接 `cat`，可改试 `/dev/mtdblockX`（块设备）；U-Boot 分区若被锁死读不出，不必强求——只要不主动擦写 `mtd0`，它就不会坏，救砖不依赖它的备份。

---

## 6. 解包：25MB 的灵魂

`ubi_r0_rootfs.bin` 是 SquashFS 只读压缩文件系统：

```bash
unsquashfs ubi_r0_rootfs.bin
ls -al squashfs-root/
# bin/ etc/ lib/ usr/ var/ overlay/  carrierapp->/var/app  config->./var/config/  sbin->/bin
```

几个值得注意的结构：`carrierapp -> /var/app` 指向可写的 `ubi_app` 卷（持久化黄金位置）；`sbin -> /bin` 说明所有命令都是单个 busybox 的软链；`overlay/` 暗示存在可写叠加层。

---

## 7. 为什么 OpenWrt 走不通

截至本文撰写时，RTL8198D **没有可用的 OpenWrt 固件**：

1. **WiFi 驱动闭源**：RTL8832AR / RTL8192XAR 仅有 Realtek SDK 私有驱动，无 mac80211 开源实现，OpenWrt 无法驱动射频；
2. **主线支持尚早**：OpenWrt 虽已将 `rtl960x`（含 RTL8198D 架构）合入代码库，但仅支持 initramfs 内存启动，以太网驱动与硬件 NAT 均未完成；
3. 强刷主线镜像只会得到一台无网口、无 WiFi 的砖。

**结论**：该平台当前的可玩路线是**魔改原厂 rootfs**（注入 Dropbear/SSH、Entware 包管理、自启脚本），利用 UBI 双槽机制刷入 Slot 1——Slot 0 原厂系统自动兜底回滚，可无限试错。

---

## 8. 复盘：本次破解的关键认知

1. **指纹先行**：`Boa 0.93.15` 一个指纹就锁定了 Realtek SDK 及其 `boaform` 接口族。
2. **鉴权模型是命门**：该 SDK 用 **IP 而非 Cookie** 维护会话，「浏览器登录 + 同 IP 访问调试地址」即可通过表单鉴权。
3. **默认凭据仍是最弱一环**：telnet 使用出厂默认 `admin/system`，与 Web 密码体系分离。
4. **裁剪不等于安全**：busybox 裁掉了 `dd`/`httpd`，却留下了 `cat`/`tftp`/`tar`，提取通道依然完整。
5. **备份优先**：全程只读，先落地 `env/kernel/rootfs` 再谈任何写操作。

---

## 附录：命令速查

```bash
# 侦察
nmap -sV -p- <ROUTER_IP>

# 唤醒 telnet（需先浏览器登录 Web 建立 IP 会话，再在地址栏访问）
# http://<ROUTER_IP>/boaform/admin/formTelnet?enable=1

# 连接（PuTTY: Telnet / 端口 2356；凭据为出厂默认）
telnet <ROUTER_IP> 2356

# 提取（路由器端）
cat /dev/mtd6 > /tmp/ubi_r0_rootfs.bin
busybox tftp -p -l /tmp/ubi_r0_rootfs.bin -r ubi_r0_rootfs.bin <PC_IP> 6969

# 解包（电脑端）
unsquashfs ubi_r0_rootfs.bin
unsquashfs -s ubi_r0_rootfs.bin   # 查看压缩参数，重打包时必须匹配
```

---

*本文仅用于安全研究与自有设备备份。愿你的路由器永远有后悔药。*
