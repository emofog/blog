---
date: 2026-11-30
draft: false
title: 'PNG 文件格式与隐写：从 chunk 结构到 LSB'
tags: [PNG, 隐写, CTF, 文件格式]
categories: [网络安全]
---

# PNG 文件格式与隐写：从 chunk 结构到 LSB

> PNG 的结构比 JPEG 直白得多：一个固定文件头，后面跟着一串带长度和 CRC 的数据块。隐写题大多就藏在这些数据块的边角料里。

---

## PNG 是什么

PNG（Portable Network Graphics）是一种位图格式，支持灰度图和彩色图。它用 Deflate 做无损压缩，压缩率通常不如 JPEG，但不会丢细节，适合截图、图标和需要反复编辑的图片。

PNG 文件由文件头和数据块组成：

```text
文件头 + 数据块 + 数据块 + ...
```

文件头固定 8 字节：

```text
89 50 4E 47 0D 0A 1A 0A
```

这 8 个字节同时起到格式标识和传输校验的作用。`0D 0A` 能防止 FTP 文本模式把换行改掉，`1A` 在 DOS 下是文件结束符，可以避免图片被当成文本处理。

---

## 数据块的结构

每个数据块由四部分组成：

| 字段 | 大小（字节） | 说明 |
| --- | --- | --- |
| 长度 | 4 | 数据域的长度，不含类型、长度和 CRC |
| 类型码 | 4 | 4 个 ASCII 字母，例如 `IHDR` |
| 数据域 | 长度 | 实际数据 |
| CRC | 4 | 对类型码和数据域计算的 CRC-32 |

长度和 CRC 都是大端序。CRC 的计算范围是“类型码 + 数据域”，不包括长度字段。

PNG 定义了两类数据块：

- 关键数据块：`IHDR`、`PLTE`、`IDAT`、`IEND`，解码器必须认识。
- 辅助数据块：`tEXt`、`pHYs`、`gAMA` 等，可选，不认识可以跳过。

类型码的第一个字节的第 5 位（值 32）表示辅助位。大写字母的该位是 0，所以关键块都是大写开头；小写开头的是辅助块。第二个字节的第 5 位表示是否私有，第三个表示是否符合规范，第四个表示是否可以安全复制。实际做题时记住“大写关键、小写辅助”就够了。

数据块有顺序要求：

- `IHDR` 必须是第一个。
- `IEND` 必须是最后一个。
- `PLTE` 在 `IDAT` 之前。
- `IDAT` 必须连续出现，不能和其他块交错。

违反顺序的文件有的解码器能打开，有的直接报错。CTF 里经常利用这一点藏东西。

---

## 关键数据块

### IHDR

`IHDR` 固定 13 字节，描述图像的基本参数：

| 偏移 | 字段 | 长度 | 说明 |
| --- | --- | --- | --- |
| 0 | Width | 4 | 图像宽度，像素 |
| 4 | Height | 4 | 图像高度，像素 |
| 8 | Bit depth | 1 | 位深：1、2、4、8、16 |
| 9 | Color type | 1 | 颜色类型 |
| 10 | Compression | 1 | 压缩方法，固定 0（Deflate） |
| 11 | Filter | 1 | 滤波方法，固定 0 |
| 12 | Interlace | 1 | 0 表示不隔行，1 表示 Adam7 |

颜色类型和通道数：

| Color type | 含义 | 通道数 | 允许的位深 |
| --- | --- | --- | --- |
| 0 | 灰度 | 1 | 1、2、4、8、16 |
| 2 | 真彩色 | 3 | 8、16 |
| 3 | 索引色 | 1 | 1、2、4、8 |
| 4 | 灰度 + Alpha | 2 | 8、16 |
| 6 | 真彩色 + Alpha | 4 | 8、16 |

每像素位数是“通道数 × 位深”。比如 RGB 8 位是 24 位，RGBA 8 位是 32 位。计算每行字节数时要注意位深小于 8 的情况，索引色和灰度图都可能一个字节存多个像素。

### PLTE

调色板，只在颜色类型 3 时出现。每个颜色 3 字节，按 RGB 排列。调色板最多 256 项，像素数据存的是索引。

### IDAT

图像数据，可能有一个或多个。把所有 `IDAT` 的数据域按顺序拼起来，得到一个 zlib 压缩流。解压后是按扫描行排列的像素数据。

### IEND

结束块，长度固定为 0，数据域为空。后面理论上不应再有数据，但很多解码器会忽略 `IEND` 之后的内容，于是文件尾成了常见的藏数据位置。

---

## 辅助数据块

常用的辅助块：

| 类型 | 作用 |
| --- | --- |
| `tEXt` | 未压缩文本，关键字 + `\0` + 文本 |
| `zTXt` | 压缩文本 |
| `iTXt` | 国际化文本，UTF-8，支持语言标记 |
| `tIME` | 最后修改时间 |
| `pHYs` | 物理像素尺寸 |
| `gAMA` | 伽马值 |
| `cHRM` | 色度坐标 |
| `sRGB` | sRGB 色彩空间 |
| `iCCP` | ICC 色彩配置文件 |
| `bKGD` | 背景色 |
| `tRNS` | 透明度 |
| `sBIT` | 有效位数 |
| `hIST` | 调色板直方图 |
| `sPLT` | 建议调色板 |
| `eXIf` | EXIF 元数据 |

`tEXt`、`zTXt`、`iTXt` 是隐写题的高发区。作者可能把 flag 写在注释、软件名、作者字段里，或者塞进一个不起眼的自定义块。

---

## 图像数据怎么存

解压 `IDAT` 后，数据按行排列。每一行开头有一个字节表示滤波类型：

| 值 | 滤波 | 说明 |
| --- | --- | --- |
| 0 | None | 原样 |
| 1 | Sub | 减去左侧像素 |
| 2 | Up | 减去上方像素 |
| 3 | Average | 减去左侧和上方的平均 |
| 4 | Paeth | 按 Paeth 预测器选择 |

滤波后的字节再交给 Deflate 压缩。解码时要先解压，再按行逆滤波。Python 的 Pillow、OpenCV 和浏览器都封装了这些步骤，手工解析时则需要自己处理。

知道这一点对隐写有用：LSB 通常直接改像素值，滤波和压缩会把它打散，所以提取时要用图像库解码后的像素，而不是直接对 `IDAT` 字节取最低位。

---

## 解析 PNG 的 chunk

用 Python 走一遍所有数据块：

```python
import struct
import zlib

data = open("flag.png", "rb").read()
assert data[:8] == b"\x89PNG\r\n\x1a\n"

pos = 8
while pos < len(data):
    length = struct.unpack(">I", data[pos:pos + 4])[0]
    ctype = data[pos + 4:pos + 8]
    chunk = data[pos + 8:pos + 8 + length]
    crc = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])[0]
    ok = crc == (zlib.crc32(ctype + chunk) & 0xffffffff)
    print(ctype.decode("latin1"), length, "CRC ok" if ok else "CRC bad")
    pos += 12 + length
```

输出里如果出现陌生的块名、异常的长度，或者 CRC 校验失败，就值得停下来看看。

`pngcheck` 更省事：

```bash
pngcheck -v flag.png
```

它会列出每个块的长度、位置和 CRC 状态，末尾还会给出图像参数。

---

## 常见隐写方式

### 1. 文本元数据

先看 `tEXt`、`zTXt`、`iTXt`：

```bash
exiftool flag.png
pngcheck -v flag.png
strings -n 6 flag.png
```

`exiftool` 会把作者、软件、注释、时间都列出来。`strings` 简单粗暴，适合快速找可读文本。有些题目把内容 Base64 或十六进制编码后再写进注释，看到一长串字符不要放过。

### 2. IEND 之后的附加数据

`IEND` 的长度是 0，结构固定 12 字节：4 字节长度、4 字节类型、4 字节 CRC。很多工具只读到 `IEND` 就停，后面的字节不会被当成图片内容。

```python
data = open("flag.png", "rb").read()
i = data.find(b"IEND")
print(data[i + 8:])
```

`i + 8` 跳过类型码和 CRC，后面就是附加数据。也可能是另一个完整的文件，比如 ZIP、PNG 或文本。

```bash
binwalk flag.png
foremost flag.png
```

`binwalk` 能识别内嵌的文件签名，`foremost` 可以直接 carve 出来。

### 3. LSB 最低有效位

LSB（Least Significant Bit）把数据写进像素值的最低位。8 位 RGB 每个通道有 8 位，改最低位对肉眼几乎没影响。一张 1000×1000 的 RGB 图有 300 万字节可用，藏几 KB 文本绰绰有余。

提取时按固定顺序读每个通道的最低位，再每 8 位拼成一个字节。常见顺序是逐行、RGB 三通道：

```python
from PIL import Image

def bits_to_bytes(bits):
    out = bytearray()
    for i in range(0, len(bits) - 7, 8):
        value = 0
        for bit in bits[i:i + 8]:
            value = (value << 1) | bit
        out.append(value)
    return bytes(out)

img = Image.open("flag.png").convert("RGB")
bits = []
for y in range(img.height):
    for x in range(img.width):
        r, g, b = img.getpixel((x, y))
        bits.extend([r & 1, g & 1, b & 1])

data = bits_to_bytes(bits)
print(data[:200])
```

通道顺序、位序、行列方向都可能变。题目可能只用红色通道，可能从最低位读到最高位，也可能先列后行。`zsteg` 会自动试很多组合：

```bash
zsteg -a flag.png
zsteg -E "b1,rgb,lsb,xy" flag.png > out.bin
```

`b1` 表示取 1 位，`rgb` 是通道，`lsb` 是最低位，`xy` 是扫描方向。`-a` 会跑一遍常见组合，适合先扫盲。

`stegsolve` 是图形化工具，可以逐位平面查看，也能做通道加减、XOR、灰度化。LSB 题用眼睛看位平面往往比写脚本快。

### 4. 调色板和透明度

索引色 PNG 的像素存的是调色板下标。数据可以藏在：

- 未被像素引用的 `PLTE` 项里。
- `tRNS` 的 Alpha 值里。
- 调色板项的顺序里。
- 索引值的最低位里。

`zsteg` 和 `stegsolve` 能覆盖一部分，剩下的要自己解析 `PLTE` 和 `tRNS`。如果图片看起来颜色很奇怪，或者调色板项数远大于实际用到的颜色，优先怀疑这里。

### 5. 改 IHDR 尺寸

CTF 经典操作：图片显示不全，实际像素数据比 `IHDR` 声明的更高或更宽。把高度改大，CRC 重新算，隐藏的下半部分就出来了。

```python
import struct
import zlib

data = bytearray(open("flag.png", "rb").read())

# IHDR 数据从偏移 16 开始：宽 4 字节，高 4 字节
width, height = struct.unpack(">II", data[16:24])
new_height = height * 2
data[20:24] = struct.pack(">I", new_height)

# CRC 覆盖类型码 + 数据域，即 data[12:29]
crc = zlib.crc32(data[12:29]) & 0xffffffff
data[29:33] = struct.pack(">I", crc)

open("flag_fixed.png", "wb").write(data)
```

改宽度要小心，因为每行的字节数变了，后面的像素会错位。改高度通常更安全，前提是 `IDAT` 里确实还有多出来的扫描行。如果解压后的数据不够，解码器会报错或者补黑。

有些题把高度改小，让图片只显示上半部分；有些题只改高度不改 CRC，这时 `pngcheck` 会报 CRC 错误，反而提示了方向。

### 6. IDAT 里的额外数据

把所有 `IDAT` 拼起来解压，正常应该刚好得到“行数 × 每行字节数”。如果解压后还有剩余，或者 zlib 流结束后还有字节，就可能有东西：

```python
import zlib

idat = b"".join(chunks)  # 所有 IDAT 数据域
raw = zlib.decompress(idat)
print(len(raw))

d = zlib.decompressobj()
d.decompress(idat)
print(d.unused_data[:100])
```

`unused_data` 是 zlib 流结束后的剩余字节。它可能是另一个压缩流、明文，或者填充数据。

还有一种情况是多个 `IDAT` 之间插入了其他块，或者 `IDAT` 长度异常。`pngcheck -v` 和手工解析都能看出来。

### 7. 位平面和通道分析

把每个像素的某一位单独抽出来，画成黑白图，就是位平面。LSB 藏的数据在最低位平面上通常表现为噪声，而正常图像的最低位也像噪声，需要结合通道和位置判断。

`stegsolve` 的位平面视图、`zsteg` 的多组合扫描、Python 的 NumPy 切片都能做这件事。除了最低位，还要看：

- 不同通道的差值。
- Alpha 通道是否被单独使用。
- 调色板索引的位平面。
- 图像左右或上下是否对称，可能有 XOR 痕迹。

### 8. CRC 相关的题

CRC 本身不是加密，但可以暴露篡改。`pngcheck` 报某个块 CRC 错误，说明数据被改过，或者长度字段不对。

如果 `IHDR` 的宽高被改过而 CRC 没更新，可以用 CRC 反推尺寸。假设宽度已知，只爆破高度：

```python
import struct
import zlib

data = bytearray(open("flag.png", "rb").read())
target = struct.unpack(">I", data[29:33])[0]

for h in range(1, 10000):
    data[20:24] = struct.pack(">I", h)
    if (zlib.crc32(data[12:29]) & 0xffffffff) == target:
        print("height =", h)
        break
```

宽高都未知时做双重循环，或者用 PCRT 这类工具。PCRT（PNG Check & Repair Tool）能检测常见的块错误并尝试修复，CTF 里很好用。

---

## 解题顺序

拿到一张 PNG，可以按这个顺序过一遍：

1. `file flag.png`，确认真的是 PNG，不是改后缀的 ZIP 或 JPEG。
2. `pngcheck -v flag.png`，看块结构、CRC、尺寸。
3. `exiftool flag.png` 和 `strings -n 6 flag.png`，找元数据和明文。
4. `binwalk flag.png`，看有没有附加文件。
5. `zsteg -a flag.png`，扫 LSB 和常见通道组合。
6. `stegsolve` 看位平面、通道、帧。
7. 检查 `IEND` 之后的数据和 `IDAT` 解压后的剩余。
8. 检查 `IHDR` 尺寸是否被裁剪，必要时改高度并修 CRC。
9. 索引色图片看 `PLTE`、`tRNS` 和未使用的调色板项。

工具总结：

| 工具 | 用途 |
| --- | --- |
| `pngcheck` | 检查块结构、CRC、尺寸 |
| `exiftool` | 读取元数据 |
| `binwalk` / `foremost` | 发现并提取附加文件 |
| `zsteg` | 自动扫描 LSB 和通道组合 |
| `stegsolve` | 位平面、通道、帧的可视化分析 |
| `PCRT` | 检测和修复 PNG 结构错误 |
| Pillow / NumPy | 自己写提取脚本 |

---

## 防御和清理

PNG 的元数据可能泄露软件版本、作者、拍摄设备和编辑历史。对外发布前可以清掉：

```bash
exiftool -all= flag.png
optipng -strip all flag.png
```

注意 `-all=` 会删除所有可删除的元数据，可能影响某些依赖颜色配置的图片。清理前留一份原图。

如果要验证图片有没有被篡改，CRC 只能发现意外损坏，挡不住有意重算 CRC 的攻击。需要完整性保证时，用签名或哈希，并把哈希放在可信渠道。

隐写本身不是漏洞，但当图片来自不可信来源时，附加数据、畸形块和超大解压结果都可能被用来绕过上传检查或消耗资源。解析这类文件时，限制尺寸、限制解压后大小、校验块顺序，比单纯检查扩展名有用。
