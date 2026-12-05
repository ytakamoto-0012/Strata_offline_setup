# Strata をオフラインPCにセットアップする（手動収集版）

インターネットにつながるPC（以下「オンラインPC」）で必要なファイルを集め、外付けディスクなどで
インターネットにつながらないPC（以下「オフラインPC」）へ運んでセットアップする手順です。

- 対象: **Strata 0.2.27**、Windows 10/11 + NVIDIA
  - Terminal（`strata` コマンド）0.1.74.4
  - Qwen3.8-Flash-Next 用エンジン 0.1.73、Qwen4-35B-A3B 用エンジン 0.1.74（どちらも CUDA 13 版）
- 入れられるモデル: **Qwen3.8-Flash-Next**（[3.5](#35-qwen38-flash-next-のモデル)〜）と **Qwen4-35B-A3B**（[3.7](#37-qwen4-35b-a3b-のモデル)〜）。
  使うモデルの分だけ集めてください。両方入れても構いません。
- 確認した範囲（2026-12-05、RTX 5060 Ti 16 GB・ドライバ 610.88）:
  - 各ファイルのバイト数と SHA-256 を、release・署名付きフィード・Strata のコードの値と照合しました。
  - Flash-Next 用エンジンは、`components install-file` で入ることを確かめました。Qwen4 用エンジンは、ファイルの照合だけで、
    `install-file` は試していません。
  - 7.1・8.1 の `--plan` が、ファイルが揃っていると「Nothing to download」になることを確かめました。
    Flash-Next は IQ2_XS、Qwen4 は UD-IQ3_XXS で確かめました。
  - **オフラインPCでの通しの実行（モデルの読み込み・応答）はしていません**。

---

## 1. 全体の流れ

```
オンラインPC                                     オフラインPC
---------------------------------------------    -------------------------------------------------
3. ファイルを集める                                5. ドライバを入れ、Terminal を展開し、エンジンを入れる
4. SHA-256 を確かめる                              6. モデルなどを所定の場所に置く
   外付けディスクにまとめる          ──運ぶ──>     7. Qwen3.8-Flash-Next を起動する
                                                  8. Qwen4-35B-A3B を起動する
                                                  9. 2回目からの起動・停止
```

| 取るもの | 通常の取得元 | オフラインでの渡し方 |
|---|---|---|
| Terminal（Python 同梱） | GitHub release | zip を展開する |
| エンジン | 署名付きフィード（GitHub release） | `strata components install-file <ファイル>` |
| モデル・画像エンコーダ | Hugging Face | データフォルダの決まった場所に置く |
| MTP ドラフト層 | Qwen の元チェックポイント | オンラインPCで作り、フォルダごと置く |

起動後のサーバーは、画像を URL で渡されたとき以外はネットに出ません（Strata の [SAFETY.md](../Strata/docs/SAFETY.md)）。

---

## 2. PC ごとのモデルと設定

| | タイプA | タイプB | タイプC |
|---|---|---|---|
| RAM | 64 GB | 256 GB | 256 GB |
| GPU | RTX PRO 4000 Blackwell 24 GB | RTX 2000 Ada 16 GB | RTX A2000 12 GB（※） |
| GPU 世代（compute capability） | sm_120 | sm_89 | sm_86 |
| **Qwen3.8-Flash-Next** | IQ2_XS、200K、画像 GPU、MTP | IQ3_S、200K、画像 GPU、MTP | 同左 |
| **Qwen4-35B-A3B** | UD-IQ4_XS、256K、画像 CPU、MTP | UD-IQ3_XXS、256K、画像 CPU、MTP | 同左 |

※ 12 GB の機種は Ampere 世代の **RTX A2000 12GB** と想定しています。どちらのエンジンも sm_75 / 86 / 89 / 120 に
対応しているので、3タイプとも同じファイルで動きます。実機の GPU は次のコマンドで確かめてください。

```bat
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv
```

### Qwen3.8-Flash-Next の設定の理由

- **モデル**: [MODELS.md](../Strata/docs/MODELS.md) の推奨に合わせています。64 GB の RAM では全サイズが入りますが、
  IQ3_S は他のソフトをほとんど開かない前提になるので、タイプA は IQ2_XS にしています。96 GB 以上は IQ3_S です。
- **コンテキスト**: 必要条件が「160000 以上」なので **204800（200K）** にします。学習時の長さ 262144 より短いので、
  RoPE スケーリングは入りません。
  - RAM に余裕があれば KV ストリーミングが自動で有効になります。KV キャッシュの本体を RAM に置く方式で、
    コンテキストを長くしても VRAM はほとんど増えません。
  - 8-bit KV の 200K で、RAM の使用量は約 2.8 GB 増えます。必要な RAM の目安はタイプA が 48 + 2.8 + 1 = 51.8 GB ≦ 64 GB、
    タイプB・C が 62 + 2.8 + 1 = 65.8 GB ≦ 256 GB です。
- **画像**: `--vision gpu` で画像を GPU で読みます。Strata の既定は「VRAM 24 GB 未満は CPU で読む」なので、タイプB・C は
  この指定が必要です。GPU で読むと VRAM を約 1〜1.4 GB 使い、文章の出力が数 % 遅くなります。文章の速さを優先するなら
  `--vision on` にしてください（B・C では CPU で読みます）。
- **ドラフト**: `--drafting mtp` を付けます。付けないと、GPU によっては DFlash2 という別のドラフトを選び、
  そのファイルをネットから取りに行きます。

参考になる実測値（[DETAILS.md](../Strata/docs/DETAILS.md)）: RTX 5070（12 GB）+ Ryzen 5 7600 + 64 GB RAM、IQ2_XS、
262K のプロンプト（エンジン 0.1.22）で、出力 52.8 tokens/s、プロンプトの読み込み 1,181 tokens/s。上の3タイプでは測っていません。

### Qwen4-35B-A3B の設定の理由

- **モデル**: Unsloth の GGUF（UD 系）を使います。
  - Strata 独自の .strata 版（Compact / Balanced / Ultra）は、NVIDIA では画像を読めません（`--plan` に
    「cannot read pictures yet」と出ます）。そのため、この手順では使いません。
  - UD-IQ4_XS は「24 GB の GPU に全部載る」サイズで、タイプA に使います。
  - UD-IQ3_XXS は「12〜16 GB の GPU 向けの一番小さい」サイズで、タイプB・C に使います。12 GB の GPU には全部は載らないので、
    残りは RAM から読みます（遅くなりますが動きます）。
- **コンテキスト**: **256K（262144）** にします。メニューにある長さで、必要条件の 160000 以上を満たします。
  KV は int8 で、256K のとき約 2.6 GiB です。
- **画像**: 画像エンコーダ（`mmproj-BF16.gguf`）は CPU で読みます。GPU では読みません。
- **MTP**: Qwen の元チェックポイントから作るドラフト層（`mtp-rt`、約 0.9 GB）を運びます。
- **考える強さ**: 既定は `high` です。`--effort off|low|high|xhigh` で変えられ、リクエストごとにも変えられます。
- **チューニング**: Qwen4 では行われません（`--tune` は付けても使われません）。

参考になる実測値（Strata の [docs/bench-results](../Strata/docs/bench-results/)）: RTX 4090 での UD-IQ3_XXS などの報告があります。
上の3タイプでは測っていません。

---

## 3. オンラインPCで集める

### 3.0 用意するもの

- Windows 10/11 の PC（GPU も Python も要りません）
- curl（Windows 10/11 に標準で入っています）
- 外付けディスク（全部集めた場合の目安）:
  - Qwen3.8-Flash-Next（IQ2_XS と IQ3_S の両方、画像エンコーダ、MTP）: 約 **135 GB**
  - Qwen4-35B-A3B（UD-IQ4_XS と UD-IQ3_XXS の両方、画像エンコーダ、MTP）: 約 **52 GB**

以下では、外付けディスクを `E:`、作業フォルダを `E:\StrataOffline` とします。

### 3.1 フォルダ構成（最終形）

```
E:\StrataOffline\
  01_driver\    NVIDIA ドライバ（GPU ごと。580.65 以上）
  02_terminal\  strata-control-0.1.74.4-windows-x86_64.zip
  03_engine\    strata-engine-0.1.73-windows-x86_64-cuda-cuda13.tar.gz      （Qwen3.8-Flash-Next 用）
                strata-q4-lite-0.1.74-windows-x86_64-cuda-cuda13.tar.gz     （Qwen4-35B-A3B 用）
  04_models\                                    （Qwen3.8-Flash-Next）
     mmproj-Qwen3.8-Flash-Next-BF16.gguf
     IQ2_XS\   Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
               Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf
     IQ3_S\    Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
               Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
  05_mtp\
     mtp\      （Qwen3.8-Flash-Next の MTP ドラフト層一式。rt\experts.bin を含む）
  06_qwen4\                                     （Qwen4-35B-A3B）
     Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf    （タイプA 用）
     Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf   （タイプB・C 用）
     Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf   （全タイプ共通）
     mmproj-BF16.gguf                               （全タイプ共通）
     mtp-rt\   （Qwen4 の MTP ドラフト層。dense.bin、experts.bin など）
```

### 3.2 NVIDIA ドライバ

<https://www.nvidia.com/drivers> から GPU ごとにドライバを落とし、`01_driver\` に入れます。
**580.65 以上**が必要です（エンジンが CUDA 13 でビルドされているため）。これ未満だと、エンジンを入れるときに断られます。

### 3.3 Terminal（Python 同梱、63 MB）

```bat
mkdir E:\StrataOffline\02_terminal
curl -L -o E:\StrataOffline\02_terminal\strata-control-0.1.74.4-windows-x86_64.zip https://github.com/Niko1221/Strata/releases/download/v0.2.27/strata-control-0.1.74.4-windows-x86_64.zip
```

`install.ps1` が取ってくるものと同じファイルです（release の `install-manifest.txt` の `windows-x86_64` の行）。
中には `bin\strata.cmd`、Python 3.12.15、Strata の各ツールが入っています。エンジンとモデルは入っていません。

### 3.4 エンジン

使うモデルの分だけ落とします。

```bat
mkdir E:\StrataOffline\03_engine
cd /d E:\StrataOffline\03_engine
:: Qwen3.8-Flash-Next 用（513 MB）
curl -L -O https://github.com/Niko1221/Strata/releases/download/v0.2.25/strata-engine-0.1.73-windows-x86_64-cuda-cuda13.tar.gz
:: Qwen4-35B-A3B 用（590 MB）
curl -L -O https://github.com/Niko1221/Strata/releases/download/v0.2.26/strata-q4-lite-0.1.74-windows-x86_64-cuda-cuda13.tar.gz
```

- URL のタグが v0.2.25 / v0.2.26 なのは正しい値です。0.2.27 の署名付きフィードが、Windows・CUDA 13 用のエンジンとして
  これらのファイルを指しています。
- どちらにも、エンジン本体、画像エンコーダ用の `strata-vision.exe`、CUDA のライブラリ、署名付きの目録が入っています。

### 3.5 Qwen3.8-Flash-Next のモデル

URL の `ed59f92…` は Strata が固定しているリビジョンです。必ずこのリビジョンから落としてください。

```bat
set R=https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09
```

**タイプA 用（IQ2_XS）**

```bat
mkdir E:\StrataOffline\04_models\IQ2_XS
cd /d E:\StrataOffline\04_models\IQ2_XS
curl -L -C - -O %R%/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
curl -L -C - -O %R%/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf
```

**タイプB・C 用（IQ3_S）**

```bat
mkdir E:\StrataOffline\04_models\IQ3_S
cd /d E:\StrataOffline\04_models\IQ3_S
curl -L -C - -O %R%/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
copy E:\StrataOffline\04_models\IQ2_XS\Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
```

**画像エンコーダ（全タイプ共通）**

```bat
cd /d E:\StrataOffline\04_models
curl -L -C - -O %R%/mmproj-Qwen3.8-Flash-Next-BF16.gguf
```

- shard 2 は、どのサイズでも中身が同じファイルです。IQ2_XS の shard 2 をコピーして名前を変えれば、落とし直す必要はありません。
- `-C -` を付けると、途中で切れたダウンロードを続きから再開できます。

| ファイル | バイト数 | SHA-256 |
|---|---:|---|
| `IQ2_XS/…-IQ2_XS-00001-of-00002.gguf` | 39,225,954,592 | `92cee27ae5bbadcd732416a0f7a7f0acc092399dbbe8f5a5efa707c2ec0a49d7` |
| `IQ3_S/…-IQ3_S-00001-of-00002.gguf` | 54,817,524,224 | `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3` |
| `…-00002-of-00002.gguf`（全サイズ共通） | 28,800,138,432 | `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113` |
| `mmproj-Qwen3.8-Flash-Next-BF16.gguf` | 907,543,008 | `b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0` |

### 3.6 Qwen3.8-Flash-Next の MTP ドラフト層

MTP ドラフト層は投機的デコード用の小さな層で、出力を約2倍速くします。Strata は Qwen の元チェックポイントから、
HTTP の範囲指定で MTP の部分（約 5 GB）だけを読み出して作ります。オフラインPCではこれができないので、オンラインPCで作って
フォルダごと運びます。モデルのサイズに関係なく、1つで共通です。

**方法1: Strata をセットアップ済みの PC からコピーする**

その PC の `Strata-data\mtp\` フォルダ（`rt\experts.bin` を含む約 6.6 GB）を、そのまま `E:\StrataOffline\05_mtp\mtp\` に
コピーします。

**方法2: オンラインPCで作る**（Terminal に同梱の Python を使います）

```bat
:: Terminal を作業用に展開する（パスの短い場所に）
mkdir C:\w\strata-terminal
tar -xf E:\StrataOffline\02_terminal\strata-control-0.1.74.4-windows-x86_64.zip -C C:\w\strata-terminal
cd /d C:\w\strata-terminal

set M=E:\StrataOffline\05_mtp\mtp
python\python.exe tools\mtp_fetch.py fetch  --out %M%
python\python.exe tools\mtp_pack.py  --src %M% --experts q2_0 --out %M%\mtp-q2_0.gguf
python\python.exe tools\mtp_rt.py    --gguf %M%\mtp-q2_0.gguf --out %M%\rt
python\python.exe tools\mtp_fetch.py verify --out %M%
```

- Strata がセットアップのときに実行するのと同じコマンドです。
- 最後の `verify` が終了コード 0 で終われば、取得したテンソルは固定リビジョンの SHA-256 と一致しています
  （終了コード 3 は、壊れたテンソルがあるという意味です）。`fetch` は途中で止まっても、もう一度実行すれば続きから再開します。
- `tar` は Windows 標準の `C:\Windows\System32\tar.exe` です。Git for Windows などの別の tar が先に見つかる環境では、
  フルパスで呼んでください。
- できあがった `mtp\` には `tensors\`、`mtp-manifest.json`、`rt\experts.bin` などが入っています。
  `tensors\` と `mtp-manifest.json` も消さずに運んでください。オフラインPCで Strata がこれを使って照合します。

### 3.7 Qwen4-35B-A3B のモデル

URL の `85a5118…` は Strata が固定しているリビジョンです。必ずこのリビジョンから落としてください。

```bat
set U=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c
mkdir E:\StrataOffline\06_qwen4
cd /d E:\StrataOffline\06_qwen4

:: タイプA 用（UD-IQ4_XS）
curl -L -C - -O %U%/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
:: タイプB・C 用（UD-IQ3_XXS）
curl -L -C - -O %U%/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
:: 全タイプ共通（shard 2 と画像エンコーダ）
curl -L -C - -O %U%/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
curl -L -C - -O %U%/mmproj-BF16.gguf
```

- shard 2 は、どのサイズでも中身が同じファイルです。Strata は **`UD-Q4_K_XL` の名前のファイル**を探すので、
  `UD-Q4_K_XL` のフォルダから落として、名前を変えずに使ってください。

| ファイル | バイト数 | SHA-256 |
|---|---:|---|
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` | 17,214,963,808 | `5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb` |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`（共通） | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `mmproj-BF16.gguf`（共通） | 902,822,144 | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

### 3.8 Qwen4-35B-A3B の MTP ドラフト層

Qwen4 のドラフト層（`mtp-rt`）も、Qwen の元チェックポイントから作ります。モデルのサイズに関係なく、1つで共通です。

**方法1: Strata で Qwen4 の UD 系をセットアップ済みの PC からコピーする**

その PC の `Strata-data\models\qwen4-35b-a3b\mtp-rt\` フォルダ（約 0.9 GB）を、そのまま
`E:\StrataOffline\06_qwen4\mtp-rt\` にコピーします。中身は `dense.bin`、`dense.txt`、`experts.bin`、`experts.txt` です。

**方法2: オンラインPCで作る**（3.6 の方法2で展開した Terminal を使います）

```bat
cd /d C:\w\strata-terminal
set W=C:\w\qwen4-mtp-work
python\python.exe tools\mtp_fetch.py fetch --out %W% --repo https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/849378c8db0d4537b7c6731738147378729d8920/
python\python.exe tools\mtp_pack.py --src %W% --experts q8_0 --out %W%\mtp-q8_0.gguf
python\python.exe tools\mtp_rt.py --gguf %W%\mtp-q8_0.gguf --out E:\StrataOffline\06_qwen4\mtp-rt
rmdir /s /q %W%
```

- Strata が Qwen4 のセットアップで実行するのと同じ3つのコマンドです（約 5 GB を読み出します。作業フォルダは最後に消して構いません）。
- この方法2は、手順書の作成時に単体では実行していません。うまくいかないときは方法1を使ってください。

---

## 4. SHA-256 を確かめる

運ぶ前にオンラインPCで確かめます。

```powershell
Get-FileHash -Algorithm SHA256 E:\StrataOffline\02_terminal\*.zip
Get-FileHash -Algorithm SHA256 E:\StrataOffline\03_engine\*.tar.gz
Get-FileHash -Algorithm SHA256 E:\StrataOffline\04_models\IQ2_XS\*.gguf
Get-FileHash -Algorithm SHA256 E:\StrataOffline\04_models\IQ3_S\*.gguf
Get-FileHash -Algorithm SHA256 E:\StrataOffline\04_models\*.gguf
Get-FileHash -Algorithm SHA256 E:\StrataOffline\06_qwen4\*.gguf
```

（コマンドプロンプトなら `certutil -hashfile <ファイル> SHA256`）

| ファイル | バイト数 | SHA-256 |
|---|---:|---|
| `strata-control-0.1.74.4-windows-x86_64.zip` | 63,427,380 | `2e69d2693ae79f278dcd109ebc6cc182f459d4950558cc97c69a351c7fa19611` |
| `strata-engine-0.1.73-windows-x86_64-cuda-cuda13.tar.gz` | 513,439,435 | `565f9ef08481ea807edc19f9ea6f9b30356758089c0eb2bf6265e84c3379b186` |
| `strata-q4-lite-0.1.74-windows-x86_64-cuda-cuda13.tar.gz` | 590,268,886 | `11ed1b77d2142d684bb708d76c8168f39290473fb99845c8091d799025c708dd` |

モデルの値は [3.5](#35-qwen38-flash-next-のモデル) と [3.7](#37-qwen4-35b-a3b-のモデル) の表のとおりです。

オフラインPCでも、次の照合は Strata が自分で行います。

- **エンジン**: 目録の署名と、中の全ファイルのハッシュ。改ざんされたファイルや壊れたファイルは入りません。
- **モデルと画像エンコーダ**: 固定のサイズと SHA-256。合わないファイルは使われず、ネットから取り直そうとして止まります。
- **Qwen3.8-Flash-Next の MTP**: 固定リビジョンのテンソルの SHA-256。

---

## 5. オフラインPC: ドライバ・Terminal・エンジン

### 5.1 ドライバ

`01_driver\` のドライバをインストールして再起動します。`nvidia-smi` を実行し、ドライバが **580.65 以上**であること、
GPU が表示されることを確かめます。

### 5.2 運んだファイルをコピーする

```bat
robocopy E:\StrataOffline C:\StrataOffline /E
```

（ディスクに余裕が無ければ、モデルと MTP は 6 章で外付けディスクから直接コピーして構いません。）

### 5.3 Terminal を展開する

インストーラー（`install.ps1`）はネットに接続するので使いません。zip を展開します。管理者権限は要りません。

```bat
mkdir C:\Strata\terminal
tar -xf C:\StrataOffline\02_terminal\strata-control-0.1.74.4-windows-x86_64.zip -C C:\Strata\terminal
cd /d C:\Strata\terminal
bin\strata.cmd --version
:: → strata 0.2.27 (build 0.1.74.4; python 3.12.15 at C:\Strata\terminal\python\python.exe)
```

- 以下のコマンドは、すべて `C:\Strata\terminal` で `bin\strata.cmd` として実行します。
- どこからでも `strata` と打ちたい場合は、Windows の「環境変数」の画面でユーザーの `Path` に `C:\Strata\terminal\bin` を
  足してください（`setx PATH ...` は既存の値を切り詰めることがあるので使いません）。
- PC に別の Python が入っていても関係ありません。Terminal は同梱の Python だけを使います。
- パスは短くしてください。長いパスだと、展開や起動で失敗することがあります。

### 5.4 エンジンを入れる

使うモデルの分だけ入れます。

```bat
cd /d C:\Strata\terminal
:: Qwen3.8-Flash-Next 用
bin\strata.cmd components install-file C:\StrataOffline\03_engine\strata-engine-0.1.73-windows-x86_64-cuda-cuda13.tar.gz
:: Qwen4-35B-A3B 用
bin\strata.cmd components install-file C:\StrataOffline\03_engine\strata-q4-lite-0.1.74-windows-x86_64-cuda-cuda13.tar.gz
```

Flash-Next 用では、次のように出ます。

```
  Unpacking the engine file
  Checking the package signature and every file
  Test-starting engine 0.1.73 windows-x86_64-cuda-cuda13 before switching to it
  Switching to engine 0.1.73 windows-x86_64-cuda-cuda13
  Engine 0.1.73 is installed and will be used on the next start
Engine  none -> 0.1.73   updated (tested: no model is installed yet, so the engine was run with --version only)
```

- ネットには接続しません。署名、全ファイルのハッシュ、この PC の GPU とドライバに合うかを確かめてから入れます。
- 入る場所は次のとおりです。
  - Flash-Next 用: `%LOCALAPPDATA%\Strata\components\engine\0.1.73-windows-x86_64-cuda-cuda13\`
  - Qwen4 用: `%LOCALAPPDATA%\Strata\components\shapes\q4_lite\engine\0.1.74-windows-x86_64-cuda-cuda13\`
- モデルを起動している間は入れられません（「is serving」と聞かれます）。`launch --stop` で止めてから実行してください。

---

## 6. オフラインPC: ファイルを所定の場所に置く

データフォルダを `C:\Strata-data` とします。**SSD に置いてください**。HDD だと、大きな表をランダムに読むときに
プロンプトの処理が数分止まることがあります。

置くのはファイルだけです。ほかに作るものはありません。初回の起動で、Strata が固定のサイズと SHA-256 でファイルを
照合します（ネットは使いません。数分かかります）。

### 6.1 Qwen3.8-Flash-Next

空き容量の目安は、タイプA（IQ2_XS）が約 85 GB、タイプB・C（IQ3_S）が約 100 GB です。

```bat
:: モデル（タイプA）
robocopy C:\StrataOffline\04_models\IQ2_XS C:\Strata-data\models\IQ2_XS *.gguf
:: モデル（タイプB・C）
robocopy C:\StrataOffline\04_models\IQ3_S C:\Strata-data\models\IQ3_S *.gguf
:: 画像エンコーダ（モデルのフォルダではなく、1つ上の models\ に置く）
copy C:\StrataOffline\04_models\mmproj-Qwen3.8-Flash-Next-BF16.gguf C:\Strata-data\models\
:: MTP ドラフト層
robocopy C:\StrataOffline\05_mtp\mtp C:\Strata-data\mtp /E
```

置き場所は次のコマンドで確かめられます（フォルダ名とファイルの大きさを読むだけです）。

```bat
bin\strata.cmd models explain IQ3_S --data-dir C:\Strata-data
```

`Uses: C:\Strata-data\models\IQ3_S` と出て、「will download the model」と出なければ合っています。

### 6.2 Qwen4-35B-A3B

すべて `C:\Strata-data\models\qwen4-35b-a3b\` に置きます。初回の起動で、Strata が同じフォルダにエンジン用の
ファイル（`trunk40-UD-….gguf`、約 17〜20 GB）を作ります。データフォルダの `packs\` にも小さなフォルダ（約 0.8 GB）を作ります。
空き容量の目安は、タイプA が約 60 GB、タイプB・C が約 50 GB です。

**タイプA**

```bat
set Q=C:\Strata-data\models\qwen4-35b-a3b
mkdir %Q%
copy C:\StrataOffline\06_qwen4\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf %Q%\
copy C:\StrataOffline\06_qwen4\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf %Q%\
copy C:\StrataOffline\06_qwen4\mmproj-BF16.gguf %Q%\
robocopy C:\StrataOffline\06_qwen4\mtp-rt %Q%\mtp-rt /E
```

**タイプB・C**

```bat
set Q=C:\Strata-data\models\qwen4-35b-a3b
mkdir %Q%
copy C:\StrataOffline\06_qwen4\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf %Q%\
copy C:\StrataOffline\06_qwen4\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf %Q%\
copy C:\StrataOffline\06_qwen4\mmproj-BF16.gguf %Q%\
robocopy C:\StrataOffline\06_qwen4\mtp-rt %Q%\mtp-rt /E
```

### 6.3 置いたあとの形

```
C:\Strata\terminal\                 （Terminal。bin\strata.cmd、python\ など）
C:\Strata-data\
  models\mmproj-Qwen3.8-Flash-Next-BF16.gguf
  models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
  models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
  mtp\rt\experts.bin                （ほか Flash-Next の mtp 一式）
  models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
  models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
  models\qwen4-35b-a3b\mmproj-BF16.gguf
  models\qwen4-35b-a3b\mtp-rt\dense.bin   （ほか dense.txt、experts.bin、experts.txt）
%LOCALAPPDATA%\Strata\components\   （5.4 で入れたエンジン）
```

（タイプB・C の例です。タイプA は `IQ2_XS`、`UD-IQ4_XS` に読み替えてください。）

---

## 7. オフラインPC: Qwen3.8-Flash-Next を起動する

### 7.1 `--plan` で確かめる（何も変更しません）

```bat
cd /d C:\Strata\terminal
:: タイプA
bin\strata.cmd launch --plan --family qwen --model IQ2_XS --data-dir C:\Strata-data --context 204800 --vision gpu --drafting mtp --no-tui
:: タイプB・C
bin\strata.cmd launch --plan --family qwen --model IQ3_S --data-dir C:\Strata-data --context 204800 --vision gpu --drafting mtp --no-tui
```

ファイルが揃っていれば、次のように出ます（IQ2_XS で確かめた表示）。

```
Plan for 'IQ2_XS 200K':
  model     Qwen3.8-Flash-Next IQ2_XS, 68 GB
  context   200K    pictures on (the picture reader runs on the graphics card)    parallel fit to your card
  download  Nothing to download: the model is already on this computer.
  drafting  MTP
  tuning    skip    access This computer only, port 8080
  ...
Nothing was changed.
```

- `download` の行が **「Nothing to download」** であることを必ず確かめてください。
  - `About ... GB to download: the model (...)` → モデルの置き場所か名前が違う（6.1）
  - `... and the draft layer (5.2 GB)` → MTP の置き場所が違う（6.1）
  - `The engine for your graphics card is downloaded first` → エンジンが入っていない（5.4）
- `drafting` が `MTP` であることも確かめます。

### 7.2 初回の起動（チューニングして、設定を保存する）

```bat
cd /d C:\Strata\terminal
:: タイプA
bin\strata.cmd launch --family qwen --model IQ2_XS --data-dir C:\Strata-data --context 204800 --vision gpu --drafting mtp --tune quick --save-preset "IQ2_XS 200K" --yes --no-tui
:: タイプB・C
bin\strata.cmd launch --family qwen --model IQ3_S --data-dir C:\Strata-data --context 204800 --vision gpu --drafting mtp --tune quick --save-preset "IQ3_S 200K" --yes --no-tui
```

| オプション | 意味 |
|---|---|
| `--family qwen` | Qwen3.8-Flash-Next（ISTA-DASLab のファイル） |
| `--model` / `--context` | [2](#2-pc-ごとのモデルと設定) の表のとおり |
| `--data-dir C:\Strata-data` | モデル・画像エンコーダ・MTP を置いたフォルダ |
| `--vision gpu` | 画像を GPU で読む |
| `--drafting mtp` | 運んだ MTP ドラフト層を使う |
| `--tune quick` | この PC 向けに設定を測って決める（約 20 分。その間 PC は重くなります） |
| `--save-preset 名前` | この設定に名前を付けて保存する（2回目からはこの名前で起動） |
| `--yes` | 残りの質問は推奨の答えで進める |
| `--no-tui` | 画面（TUI）を出さず、起動したらアドレスを表示して戻る。サーバーは動き続ける |

進み方:

1. モデルと画像エンコーダの SHA-256 の照合（数分）
2. モデルの準備（`C:\Strata-data\packs\` にトークナイザなどを書く）
3. MTP の照合
4. 実行設定の作成（KV ストリーミングもここで決まる）
5. チューニング（約 20 分）
6. サーバーの起動。アドレスが表示されたら完了

- チューニングの結果は PC ごとに保存されます。同じタイプでも、PC ごとに実行してください。測り直すときは `--retune` を足します。
- ドラフトのトークン表（`--draft-vocab`）は、日本語の Windows なら既定の `cjk` になります。日本語で使うなら既定のままにしてください。
  タイプC で起動時に "the draft head does not fit" と出て止まる場合だけ、`--draft-vocab en` か `--mtp off` を足します。

---

## 8. オフラインPC: Qwen4-35B-A3B を起動する

Qwen3.8-Flash-Next が動いている場合は、先に `bin\strata.cmd launch --stop` で止めてください（ポートが同じ 8080 のため）。
両方を同時に動かす場合は、片方に `--port 8081` などを足します。

### 8.1 `--plan` で確かめる（何も変更しません）

```bat
cd /d C:\Strata\terminal
:: タイプA
bin\strata.cmd launch --plan --family qwen4-35b-a3b --model ud-iq4_xs --data-dir C:\Strata-data --context 262144 --vision on --no-tui
:: タイプB・C
bin\strata.cmd launch --plan --family qwen4-35b-a3b --model ud-iq3_xxs --data-dir C:\Strata-data --context 262144 --vision on --no-tui
```

ファイルが揃っていれば、次のように出ます（UD-IQ3_XXS・RTX 5060 Ti 16 GB で確かめた表示）。

```
Plan for 'UD-IQ3_XXS 256K':
  model     Qwen Qwen4-35B-A3B UD-IQ3_XXS, 31 GB
  context   256K    pictures on    parallel fit to your card
  download  Nothing to download: the model is already on this computer.
  drafting  MTP sidecar (on; --mtp off turns it off)
  tuning    skip    access This computer only, port 8080
  [!] Qwen Qwen4-35B-A3B UD-IQ3_XXS: may run slower.
  ...
Nothing was changed.
```

- `download` の行が **「Nothing to download」**、`drafting` の行が **`MTP sidecar (on ...)`** であることを確かめます。
- `[!] ... may run slower.` は、GPU にモデルが全部は載らず、一部を RAM から読むという注意です。そのまま進めて構いません。

### 8.2 初回の起動（設定を保存する）

```bat
cd /d C:\Strata\terminal
:: タイプA
bin\strata.cmd launch --family qwen4-35b-a3b --model ud-iq4_xs --data-dir C:\Strata-data --context 262144 --vision on --save-preset "Qwen4 IQ4_XS 256K" --yes --no-tui
:: タイプB・C
bin\strata.cmd launch --family qwen4-35b-a3b --model ud-iq3_xxs --data-dir C:\Strata-data --context 262144 --vision on --save-preset "Qwen4 IQ3_XXS 256K" --yes --no-tui
```

| オプション | 意味 |
|---|---|
| `--family qwen4-35b-a3b` | Qwen4-35B-A3B |
| `--model ud-iq4_xs` / `ud-iq3_xxs` | Unsloth の GGUF のサイズ（[2](#2-pc-ごとのモデルと設定) の表のとおり） |
| `--context 262144` | 256K |
| `--vision on` | 画像を読む（CPU で読みます） |
| `--save-preset 名前` | この設定に名前を付けて保存する |

進み方:

1. モデルと画像エンコーダの SHA-256 の照合（数分）
2. エンジン用のファイル（`trunk40-UD-….gguf`）と `packs\` の準備（数分。初回だけ）
3. 実行設定の作成とサーバーの起動。アドレスが表示されたら完了

- 考える強さを変えるときは `--effort off|low|high|xhigh` を足します（既定は `high`）。
- 起動時に GPU のメモリが足りずに止まる場合は、`--mtp off` を足します（VRAM が約 1 GB 減り、出力は遅くなります）。

### 8.3 動作の確認（7・8 共通）

- ブラウザで <http://127.0.0.1:8080/> を開きます（`--open` を付けると、起動時に自動で開きます）。
- API の場所:
  - OpenAI 互換: `http://127.0.0.1:8080/v1`
  - Anthropic 互換: `http://127.0.0.1:8080/v1/messages`

---

## 9. 2回目からの起動・停止

```bat
cd /d C:\Strata\terminal
bin\strata.cmd launch --preset "IQ3_S 200K" --no-tui          :: Qwen3.8-Flash-Next を起動
bin\strata.cmd launch --preset "Qwen4 IQ3_XXS 256K" --no-tui  :: Qwen4-35B-A3B を起動
bin\strata.cmd launch --status                                :: 動いているか
bin\strata.cmd launch --stop                                  :: 停止
bin\strata.cmd launch --list-presets                          :: 保存した設定の一覧
```

（タイプA は `"IQ2_XS 200K"`、`"Qwen4 IQ4_XS 256K"`。）

- 保存した設定で起動するときは、何もダウンロードしません。
- **他の PC から使う場合**は `--access lan` を足します。API キーが自動で作られ、`bin\strata.cmd launch --show-key` で
  表示できます。キー無し（`--no-api-key`）でも起動はしますが、LAN 内の誰でも使えるので勧めません。

  ```bat
  bin\strata.cmd launch --preset "IQ3_S 200K" --access lan --save-preset "IQ3_S 200K" --no-tui
  ```

- `strata update` と `install.ps1` はネットに接続するので、オフラインPCでは使えません。更新は 10 章の手順で行います。

---

## 10. 別のバージョンにするとき

モデルファイルと MTP ドラフト層は、固定リビジョンが変わらない限りそのまま使えます。オンラインPCで次を確かめ、
変わったものだけ集め直してください。

| 確かめるもの | 見る場所 | 変わっていたら |
|---|---|---|
| Terminal | release の `install-manifest.txt` の `windows-x86_64` の行 | 新しい zip を落とす |
| Flash-Next 用エンジン | release の `strata-feed.json` の `engine.packages` | その `url` のファイルを落とす |
| Qwen4 用エンジン | release の `strata-feed.json` の `shape_engines.packages` のうち `shape` が `q4_lite` のもの | その `url` のファイルを落とす |
| Flash-Next のモデル | 新しい版の `setup.py` の `HF_REVISIONS` と `ISTA_FILES` | 落とし直す |
| Flash-Next の MTP | 新しい版の `tools/mtp_fetch.py` の `PINNED_REVISION` | 3.6 の方法2で作り直す |
| Qwen4 のモデル・MTP | 新しい版の `strata_control/qwen4_family.py` の `GGUF_REVISION`、`GGUF_QUANTS`、`GGUF_FILES`、`HF_REVISION` | 落とし直す・3.8 で作り直す |
| ドライバ | 各エンジンの `min_driver` | 足りなければドライバも運ぶ |

エンジンの項目は、PowerShell で次のように見られます。

```powershell
$f = Invoke-RestMethod https://github.com/Niko1221/Strata/releases/latest/download/strata-feed.json
$f.engine.packages | Where-Object { $_.platform -eq 'windows-x86_64' -and $_.backend -eq 'cuda' -and $_.variant -eq 'cuda13' } |
  Select-Object version, url, size, sha256, @{n='min_driver'; e={$_.min_driver.nvidia}}
$f.shape_engines.packages | Where-Object { $_.shape -eq 'q4_lite' -and $_.platform -eq 'windows-x86_64' -and $_.variant -eq 'cuda13' } |
  Select-Object version, url, size, sha256, @{n='min_driver'; e={$_.min_driver.nvidia}}
```

オフラインPCでの入れ替え:

- **Terminal**: 新しい zip を別のフォルダ（例 `C:\Strata\terminal-0.1.75`）に展開し、そちらの `bin\strata.cmd` を使います。
  保存した設定・チューニングの結果・データフォルダの場所はユーザーのフォルダに記録されているので、そのまま使われます。
  古いフォルダは、新しい方で動くことを確かめてから消します。
- **エンジン**: 新しいパッケージを `bin\strata.cmd components install-file <ファイル>` で入れます。前のエンジンは残るので、
  問題があれば `bin\strata.cmd components rollback` で戻せます。Flash-Next はエンジンが変わるとチューニングの結果に
  「確認が必要」の印が付くので、`--retune` で測り直してください。

---

## 付録A: うまくいかないとき

| 表示 | 原因と対処 |
|---|---|
| `install-file` で `needs NVIDIA driver 580.65 or newer` | ドライバを 580.65 以上にする |
| `install-file` で `this file did not pass the security check` / `cannot be read as a package` | エンジンのファイルが壊れている。SHA-256 を確かめてコピーし直す |
| `install-file` で `is not a Strata engine for this PC` | 別の GPU 用・別の OS 用のファイル。3.4 のファイルか確かめる |
| `install-file` で `... is serving. Wait for it to stop ...?` | モデルが動いている。`launch --stop` してから実行する |
| `--plan` で `The engine for your graphics card is downloaded first` / 起動時に `Strata couldn't find an engine for this computer` | エンジンが入っていない。5.4 をやり直す |
| `--plan` で `About ... GB to download` | モデル・MTP の置き場所か名前が違う。6 章の形と見比べる |
| 起動時に `cannot reach huggingface.co` / `did not answer` | モデルか画像エンコーダが無い、または SHA-256 が合わない（合わないファイルは `.bad` の名前で残ることがある）。SHA-256 を確かめてコピーし直す |
| `some MTP tensors are not the checkpoint's` | Flash-Next の MTP のコピーが壊れている。`mtp_fetch.py verify` が通る `mtp\` を運び直す |
| Flash-Next で `drafting` が `DFlash2` になる / DFlash2 のダウンロードを始める | `--drafting mtp` を付け忘れている |
| Qwen4 で `fetching the draft layer's tensors` と出てから `MTP is off` になる | `mtp-rt\` が無い、または置き場所が違う（6.2） |
| Qwen4 で `Compact` などの .strata 版を取りに行く | `--model ud-iq4_xs` / `ud-iq3_xxs` を付け忘れている |
| 起動時に `the draft head does not fit` | VRAM 不足。Flash-Next は `--draft-vocab en` か `--mtp off`、Qwen4 は `--mtp off` を足す |
| 画像のリクエストが遅い・止まる（Flash-Next、12 GB の GPU） | `--vision cpu` で起動し直す |
| `not enough free disk space` | データフォルダのドライブの空きを増やすか、`--data-dir` を別の SSD にする |
| ポートが使われている | 前の起動が残っている。`launch --stop` してから起動するか、`--restart` を足す |
