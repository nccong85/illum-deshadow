# illum-deshadow

[English](README.md) · [Tiếng Việt](README.vi.md) · 日本語

書類を撮影した写真から影を取り除きます。小さなネットワーク(約 430 万パラメータ)が 256×256 の照明マップを推定し、元の解像度のページをそのマップで割ります。続いて C++ の後処理が紙を白くし、残った影を整えます。文字を生成することはありません。すべての線は入力写真に由来します。

## デモ

<img src="samples/app_demo.gif" width="300" alt="影のあるレシートを e-Scanner アプリできれいにする様子">

e-Scanner の iPhone アプリの画面収録です。サンプルのレシートを選ぶと、従来の「Magic Color」フィルタでは影の部分に青みが残ります。「AI Clean」(このモデルを使うフィルタ)に切り替えてから PDF を保存します。アプリにはこのリポジトリより少し多くの補正処理が入っています。[動画 (MP4)](samples/app_demo.mp4)

## モデルの入手

[v1.0.0 リリース](https://github.com/nccong85/illum-deshadow/releases/tag/v1.0.0)からファイルを `models/` にダウンロードし、次のコマンドで確認します。

```sh
cd models && shasum -a 256 -c SHA256SUMS
```

| ファイル | 用途 |
|---|---|
| `illum_deshadow_256.onnx` | CLI、Python スクリプト、下記のベンチマーク |
| `illum_deshadow_256_fp16.tflite` | モバイルの LiteRT(ランタイムのバージョンは [MODEL_CARD.md](MODEL_CARD.md) を参照) |

## C++

CMake 3.20 以上、C++17 コンパイラ、OpenCV 4(4.5 以上。OpenCV 5 には未対応)が必要です。動作確認は macOS(Apple シリコン)のみです。Homebrew の `opencv` は現在バージョン 5 を入れるため、バージョン 4 を入れて CMake にその場所を指定してください。

```sh
brew install cmake opencv@4
export OpenCV_DIR="$(brew --prefix opencv@4)/lib/cmake/opencv4"
```

```sh
cmake -S . -B build
cmake --build build -j
ctest --test-dir build
./build/illum-deshadow models/illum_deshadow_256.onnx samples/soft_input.jpg out.jpg
```

`--model-only` を付けると後処理を省きます。テストをビルドすると GoogleTest をダウンロードします。テストを無効にするには `-DILLUM_BUILD_TESTS=OFF` を指定します。

```cpp
#include "illum_deshadow/pipeline.h"

illum_deshadow::ShadingModel model("models/illum_deshadow_256.onnx");
cv::Mat shading = model.predict(page);
cv::Mat clean = illum_deshadow::remove_shadow(page, shading);
```

別のランタイムを使う場合は、256×256 の `CV_32FC3`(BGR)照明マップを `remove_shadow` に渡してください。NaN や無限大を含むマップは `cv::Exception` で拒否されます。

## Python(モデルのみ)

```sh
pip install -r python/requirements.txt
python python/illum_deshadow.py models/illum_deshadow_256.onnx samples/soft_input.jpg out.jpg
```

## 結果

2 つの公開データセットのテスト分割を、ファイルの解像度のまま評価しました。画像ごとのスコアは `benchmark/*.csv` にあります。

| データセット | 方法 | PSNR ↑ | SSIM ↑ | RMSE ↓ | ゲイン補正後の PSNR ↑ |
|---|---|---|---|---|---|
| Jung (20) | 入力 | 12.93 | 0.796 | 61.34 | 17.81 |
| | モデルのみ | **21.67** | **0.847** | **22.89** | **23.98** |
| | 全処理 | 18.84 | 0.780 | 30.11 | 19.41 |
| Kligler (28) | 入力 | 13.25 | 0.814 | 56.75 | 14.00 |
| | モデルのみ | **20.87** | **0.870** | **27.28** | **26.79** |
| | 全処理 | 11.77 | 0.731 | 66.31 | 23.08 |

「ゲイン補正後」は、採点の前に各色チャンネルを 1 つの係数で正解画像に合わせたものです。全体の明るさとホワイトバランスの差を取り除きます。

**全処理のスコアはモデルのみより低く、Kligler では通常の PSNR で入力よりも低くなります。** 全処理は紙を白くするために作られています。一方、正解画像は紙が灰色のままです(確認した Kligler の 3 ページで約 160〜180、全処理後は約 250)。また全処理はコントラストを上げるため、残った影の境界が目立ちやすくなります。元の写真に近い結果には `--model-only` を、スキャンのような白いページには全処理を使ってください。

再現するには、各データセットを作者から入手し、テスト分割をファイル名が一致する `input/` と `target/` に配置してから実行します。

```sh
pip install -r python/requirements.txt
python benchmark/run.py path/to/test benchmark/result.csv
```

SSIM はグレー画像に 11×11 のガウス窓で計算しています。論文によって解像度や SSIM の設定が異なるため、公表されている表の数値と直接比較しないでください。

## 制限

- くっきりした影の境界は線として残ることがあります。
- 色紙は白い紙より補正が弱く、淡く平坦な色は薄くなることがあります。
- 全処理では、低解像度のページ(約 0.3 MP)でかすかな色ムラが出ることがあります。
- ごく薄い鉛筆や蛍光ペンはほとんど試していません。

## ライセンス

- コードとサンプル画像:[Apache-2.0](LICENSE)
- モデルの重み(`.onnx` と `.tflite`):[CC BY-SA 4.0](models/LICENSE)。「illum-deshadow by Nguyen Chi Cong」とこのリポジトリへのリンクを表示し、改変した重みは同じライセンスで共有してください。
- 継承(ShareAlike)条件のない商用ライセンスや、商用での組み込みのご相談は [sales@pbsolutions.io](mailto:sales@pbsolutions.io) までお問い合わせください。

評価用データセットは含まれておらず、それぞれ独自の利用条件があります。

---

**e-Scanner**(PDF と OCR に対応した書類スキャナー)の開発者より:
[App Store](https://apps.apple.com/app/id6790476934?pt=129164581&ct=github&mt=8) ·
[Google Play](https://play.google.com/store/apps/details?id=io.pbsolutions.escanner&referrer=utm_source%3Dgithub) ·
[Website](https://escanner.pbsolutions.io/ja/?utm_source=github)
