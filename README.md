# Fit-up Inspection Cell | Physical AI応用編2 最終課題

溶接に回す前のサンプル板材を上方カメラで検査し、穴の位置が規格内の部材を合格、明らかに外れた部材を手直し、判断の境界にある部材を要確認トレーへ仕分けするオリジナルのシミュレーションです。実工場の設備・個人情報・実データは使用していません。

## 再現手順（Linux / Python 3.12）

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
# 画面なしの環境では EGL / libEGL (Mesa) が必要。
# 動画生成には FFmpeg と DejaVu Sans フォントが必要。
python cell.py --output output                 # MP4とJSONを生成
python cell.py --no-video --output check       # 動画なしで計測・検証
```

## 処理の流れ

1. MuJoCoで開口の中心位置、部材位置、寸法、明るさを変えて画像を生成。
2. 画像の部材外形と開口から中心ずれを特徴量にし、ロジスティック回帰を学習。学習用と検証用は乱数の種を分離。
3. 推論結果で合格、手直し、要確認に振り分ける。同じ画像から取得した部材位置でガントリーロボットを位置決めする。
4. 吸着位置を検査してから、理想化した吸着（MuJoCoの剛体拘束）で運ぶ。
5. 拘束解除後、剛体座標が目的トレーに入ったことを確認する。各試行では新しい部材を同じ検査台から搬送する。

## 制約

実機での精度や安全性を示すものではありません。正面の穴が平方形の板だけを想定。境界例の確率は実際の不良率ではなく、合成画像で学習したモデルの出力です。吸着漏れ・錆・反射・バリ・外乱はモデル化していません。

## 使用ライブラリ

MuJoCo（Apache-2.0）、NumPy（BSD-3-Clause）、scikit-learn（BSD-3-Clause）、Pillow（HPND）、FFmpeg（配布ビルドによる）。画像・ロボットモデルはプロジェクト内で自作し、外部APIを利用しません。
