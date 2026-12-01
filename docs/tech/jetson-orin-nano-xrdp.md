---
date: 2026-12-01
draft: false
title: 'Jetson Orin Nano 远程桌面配置：GNOME 推荐方案与 XFCE4 备选'
tags: [Jetson, GNOME, xrdp, XFCE4, 远程桌面]
categories: [技术积累]
---

# Jetson Orin Nano 远程桌面配置：GNOME 推荐方案与 XFCE4 备选

> Jetson Orin Nano 上配远程桌面，优先推荐 GNOME：要么用 GNOME 自带的远程桌面，要么让 xrdp 直接拉起 GNOME 的 X11 会话。GNOME 和 xrdp 在 Jetson 上容易闪退，但把启动脚本钉死在 X11 后可以稳定下来。如果这两条路都不顺，再退回 XFCE4。

文中的用户名和家目录用 `<用户名>` 代替，IP 是示例地址，实际操作以 `ip a` 的结果为准。

---

## 网络和前提

拓扑很简单：Windows 主机通过网线直连 Orin Nano，Windows 把已联网的网卡共享给这条直连链路。Windows 的 Internet 连接共享默认给直连网卡分配 `192.168.137.1`，Nano 会从它拿到同网段的地址，比如 `192.168.137.53`。

开启共享后，先在 Nano 上确认连通性：

```bash
ip a
ping baidu.com
```

`ip a` 能看到直连网卡的 IP，`ping baidu.com` 通了就说明共享网络生效。后面所有 apt 安装都依赖这一步。

如果 Nano 没拿到地址，检查 Windows 的共享设置，或者给直连网卡手动配一个 `192.168.137.x` 的静态地址。

---

## 推荐路线 A：GNOME 原生远程桌面

Ubuntu 22.04 的 GNOME 自带远程桌面，底层是 `gnome-remote-desktop`。它和桌面环境是一家人，不用经过 xrdp 转换，界面和操作都更接近本机，兼容性也最好。

先确认组件：

```bash
sudo apt install -y gnome-remote-desktop
```

如果机器上已经装了 xrdp，先停掉，避免两个服务抢端口：

```bash
sudo systemctl stop xrdp
sudo systemctl disable xrdp
```

然后到 Nano 本地桌面的“设置 → 共享 → 远程桌面”里打开远程控制，并设好密码。这里有个前提：得先能进一次本地图形桌面，才能把这个开关打开。纯无头部署的话，可以先用后面的 XFCE4 备选路线进去设置一次。

开好之后看监听端口：

```bash
ss -tlnp | grep -E '3389|5900'
```

3389 在听，Windows 的 `mstsc` 直接连 Nano IP 就行。只有 5900 在听，说明当前跑的是 VNC 后端，`mstsc` 连不上，得用 VNC 客户端；部分版本可以用 `grdctl rdp enable` 切到 RDP，具体看 `grdctl status` 的输出。

这条路线的好处是会话由 GNOME 自己管理，不用维护 `startwm.sh`。代价是配置入口藏在图形界面里，第一次设置还是要能进桌面。

---

## 推荐路线 B：xrdp 直接启动 GNOME

如果要在 Windows 侧继续用 `mstsc` 的标准 RDP 登录框，又想看到 GNOME 桌面，可以让 xrdp 直接启动 GNOME。关键是把会话类型钉在 X11 上，xrdp 接不了 Wayland。

安装基础组件：

```bash
sudo apt update
sudo apt install -y xrdp xorgxrdp dbus-x11 gnome-session gnome-terminal
sudo adduser xrdp ssl-cert
```

`xorgxrdp` 提供 Xorg 后端，`dbus-x11` 让桌面会话能正常起 D-Bus。`adduser xrdp ssl-cert` 把 xrdp 用户加进证书组，避免读不到 TLS 证书导致黑屏或认证错误。

覆盖 `/etc/xrdp/startwm.sh`：

```bash
sudo bash -c 'cat > /etc/xrdp/startwm.sh << "EOF"
#!/bin/sh
if test -r /etc/profile; then
    . /etc/profile
fi

unset DBUS_SESSION_BUS_ADDRESS
unset XDG_RUNTIME_DIR

export GNOME_SHELL_SESSION_MODE=ubuntu
export XDG_CURRENT_DESKTOP=ubuntu:GNOME
export XDG_SESSION_DESKTOP=ubuntu
export XDG_SESSION_TYPE=x11
exec gnome-session
EOF'
```

`XDG_SESSION_TYPE=x11` 是这条路线能不能连上的关键。GNOME 在本地默认可能走 Wayland，而 xrdp 的 Xorg 后端起的是 X11 会话。

再确认 GDM 没启用 Wayland。编辑 `/etc/gdm3/custom.conf`，在 `[daemon]` 段里加上或去掉注释：

```ini
[daemon]
WaylandEnable=false
```

改完重启机器：

```bash
sudo reboot
```

重启后 xrdp 一般会随系统起来。没起来的话手动执行：

```bash
sudo systemctl restart xrdp
```

本地 GNOME 会话和远程会话同时存在时也容易打架，必要时先结束本地会话再连：

```bash
pkill -u <用户名> -f gnome-session
```

Jetson 上 xrdp + GNOME 偶尔仍会闪退。遇到这种情况，先检查上面几项，实在不行就退回后面的 XFCE4 备选路线。

---

## 备选路线：xrdp + XFCE4

如果 GNOME 的两条路线在你的机器上都不稳，XFCE4 是最省心的兜底。它更轻，和 xrdp 的兼容性也好得多。

```bash
sudo apt install -y xfce4 xfce4-goodies
```

把 `startwm.sh` 换成直接拉起 XFCE4。默认的 `Xsession` 流程在 Jetson 上可能尝试启动 GNOME 然后以非零状态退出，xrdp 看到会话进程退出就直接断开。

```bash
sudo bash -c 'cat > /etc/xrdp/startwm.sh << "EOF"
#!/bin/sh
# xrdp X session start script

if test -r /etc/profile; then
    . /etc/profile
fi

# 清理可能冲突的会话环境变量
unset DBUS_SESSION_BUS_ADDRESS
unset XDG_RUNTIME_DIR

# 强制启动 XFCE4，而不是默认的 Xsession
exec startxfce4
EOF'
```

这里的 `unset` 是为了避免 SSH 或本地会话留下的环境变量把新会话带偏。

JetPack 6.x 上还有个偶发问题：系统生成的 `~/.xsessionrc` 第一行可能写成 `#!/bin/sh`，而里面的语法需要 bash。如果改完仍然闪退，检查一下：

```bash
head -n 1 ~/.xsessionrc
```

输出是 `#!/bin/sh` 的话改成 bash：

```bash
sed -i '1s|#!/bin/sh|#!/bin/bash|' ~/.xsessionrc
```

然后重启服务：

```bash
sudo systemctl restart xrdp
```

---

## Windows 端连接

1. 按 `Win + R`，输入 `mstsc` 回车。
2. “计算机”填 Nano 的 IP，比如 `192.168.137.53`。
3. 根据路线不同，登录界面也不一样：
   - GNOME 原生远程桌面：直接填 Nano 上的系统账户和密码。
   - xrdp 路线：Session 保持 `Xorg`，再填用户名 `<用户名>` 和密码。
4. 点 `OK`，进入桌面。

如果之前改过 session 类型，注意在 xrdp 路线里选回 `Xorg`。`Xvnc` 在 Jetson 上通常不如 `Xorg` 稳。

---

## 出问题怎么查

**xrdp 连上就闪退，日志里有 `Window manager exited with non-zero exit code`。**

先看 `startwm.sh` 是不是对应路线的版本。GNOME 路线要确认 `XDG_SESSION_TYPE=x11` 和 GDM 的 `WaylandEnable=false`；XFCE4 路线要确认脚本里是 `exec startxfce4`。本地 GNOME 会话也在跑时，先 `pkill -u <用户名> -f gnome-session` 再试。

**弹 “Authentication Required”。**

重新确认 `xrdp` 用户在 `ssl-cert` 组里，然后重启服务：

```bash
sudo adduser xrdp ssl-cert
sudo systemctl restart xrdp
```

**能连上但只有背景，没有面板和图标。**

GNOME 路线检查 `gnome-session` 是否装好；XFCE4 路线检查 `which startxfce4`：

```bash
which startxfce4
```

没有输出就重新装 `xfce4`，有输出就检查 `startwm.sh` 是不是真的执行了它。

**GNOME 原生远程桌面连不上。**

回到 `ss -tlnp | grep -E '3389|5900'` 看后端。只有 5900 时 `mstsc` 连不上，换 VNC 客户端或切 RDP；密码不对就在 GNOME 设置里重设一次。

---

## 日常传输文件

远程桌面配好之后，传文件还是 SSH 更顺手。

从 Windows 登录 Nano：

```powershell
ssh <用户名>@192.168.137.53
```

Windows 传文件到 Nano：

```powershell
scp C:\path\to\file.txt <用户名>@192.168.137.53:/home/<用户名>/
```

Nano 传文件回 Windows：

```bash
scp /home/<用户名>/file.txt <用户名>@192.168.137.1:/Users/<用户名>/Desktop/
```

最后一条里的 `192.168.137.1` 是 Windows 那侧的 ICS 网关地址，目标用户名是 Windows 的账户名，和 Nano 上的用户名不一定相同。

xrdp 解决的是“需要图形界面时不用接显示器”的问题。日常改代码、看日志、传文件，SSH 加 `scp` 依然更省事，两者配合着用最舒服。
