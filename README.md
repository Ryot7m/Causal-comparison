# Causal Inference Platform

CSVファイルと分析設定JSONを送信すると、因果推論分析を実行するAPI

## 因果分析のアウトカム反転とATE対象行

分析設定の`outcome.reverse_score`を`true`にすると、`levels`の並びに対するスコア割り当てを反転できます。CSVの値自体は変更しません。たとえば`levels: [1, 2, 3, 4, 5]`、`scores: [1, 2, 3, 4, 5]`の場合、`reverse_score: true`は元の値5をスコア1、元の値1をスコア5として扱います。研究コードで行う`6 - Q4_1`と同じ向きの順序反転です。

```json
{
  "outcome": {
    "column": "recommendation",
    "levels": [1, 2, 3],
    "scores": [1, 2, 3],
    "reverse_score": true
  }
}
```

APIは引き続き前処理後データの半分でセグメント境界を決め、その境界を全行に適用してATEとDR-CDFを計算します。そのため対象数は推定用半分だけを使っていた以前のAPIより増えます。信頼区間は選択済み境界を所与とした推定で、境界選択の変動は含みません。

CSVをアップロードすると

- 解釈可能な因果セグメンテーション
- AIPWによるセグメント別の平均処置効果推定
- DR-CDFによるアウトカム分布への効果推定

これらの評価を確認できます。

※現在のAPIは、セグメント別ATEとDR-CDFを返します。HEIは現行APIでは計算しておらず、レスポンスではnullを返します。

Swagger UIからCSVファイルと分析設定JSONを指定して実行できます。

本プロジェクトは、前処理、推定、レスポンス生成までを一連の分析パイプラインとして構築しています。

## クイックスタート

### Dockerを使用する場合

```bash
git clone https://github.com/Ryot7m/Causal-comparison.git
cd Causal-comparison
docker compose up --build
```

起動後にこちらのURLからアクセスしてください

- Swagger UI: http://localhost:8080/docs
- Health Check: http://localhost:8080/health
- Dashboard: http://localhost:8080/dashboard/

## ダッシュボード

`/dashboard/`では因果分析とML予測を実行できます。CSVと設定JSONを送信し、ジョブの状態、分析結果、予測の評価指標・特徴量重要度を確認できます。学習完了後は、学習済みモデルによる推論も同じ画面から実行できます。

1. `http://localhost:8080/dashboard/` を開きます。
2. **因果分析**または **ML 予測**を選びます。
3. CSV を選択し、表示された列名に合わせて設定 JSON を入力します。
4. 実行ボタンを押し、ジョブの状態と結果を確認します。
5. 予測モデルの学習が完了したら、モデル ID と入力行の JSON を指定して予測を実行できます。

保存済みの予測ジョブは、ダッシュボードの URL に `?job_id=` と実際のジョブ ID を付けて再表示できます。

Docker Composeでは、PostgreSQLの起動後に`migrate`サービスがAlembicマイグレーションを適用し、その後API・worker・beatが起動します。`migrate`が`Exited (0)`になるのは、マイグレーションが正常終了した状態です。

## この分析で確認できること

- 一定の因果識別仮定のもとで推定された施策効果
- セグメントごとの平均処置効果の違い
- 平均値だけでは捉えにくいアウトカム分布の変化
- 解釈可能なセグメント境界

例えば、

「情報量を改善すると推薦意向は向上するのか？」

「期待度が高い利用者ほど更新頻度は重要なのか？」

といった施策効果を観察データから推定できます。


## アーキテクチャ

```text
【Docker Compose起動時】
PostgreSQL ──起動完了──> migrate（alembic upgrade head）
                              ├──> FastAPI
                              ├──> Celery worker
                              └──> Celery Beat

【通常の分析処理】
Client
  │ POST /api/estimate（CSV + config）
  ▼
FastAPI（app/api.py）
  ├─ configを検証
  ├─ CSVを共有ストレージに保存
  ├─ ジョブをDBに登録（queued）
  └─ Redisにタスクを登録
       │
       ├── 202 Accepted + job_id をClientへ返す

Redis
  ▼
Celery worker（app/tasks.py）
  ├─ ジョブを running に更新
  ├─ 共有ストレージからCSVを読み込む
  ├─ 分析を実行（app/analysis.py、workspace/）
  └─ DBに succeeded と結果、または failed とエラーを保存

Client
  │ GET /api/jobs/{job_id}
  ▼
FastAPI ── DBからジョブ状態・結果を取得して返す

【staleジョブの定期回復】
Celery Beat
  │ 5分ごとに回復タスクを登録
  ▼
Redis
  ▼
Celery worker
  └─ 登録から60分以上経過したqueuedジョブ、
     または開始から60分以上経過したrunningジョブをfailedにし、
     保存済みCSVを削除
```

## ディレクトリ構成
```text
causal-comparison/
│
├── app/
│   ├── main.py          # FastAPIアプリケーション
│   ├── api.py           # 分析受付・ジョブ状態取得API
│   ├── analysis.py      # 分析パイプライン
│   ├── celery_app.py    # Celeryアプリケーション設定
│   ├── tasks.py         # workerが実行する分析タスク
│   ├── database.py      # PostgreSQL接続・セッション管理
│   ├── models.py        # SQLAlchemyのDBモデル
│   ├── renew.py         # 分析ジョブの登録・状態更新・取得
│   ├── storage.py       # アップロードCSVの保存・削除
│   ├── dantic.py        # リクエスト・レスポンスのPydanticモデル
│   ├── config.py        # アプリケーション設定
|   ├── predict_api.py
|   ├── predict_dantic.py
|   ├── predict_task.py
|   └── predict_storage.py
│
├── workspace/
│   ├── preprocess.py
│   ├── segmentation.py  # セグメンテーション
│   ├── calibrated.py    # 確率較正の共通処理
│   ├── aipw.py          # AIPW推定
│   ├── drcdf.py         # DR-CDF推定
│   ├── hei.py           # HEI算出
│   ├── ateplot.py       # 可視化
│   └── drcdfplot.py
│
├── predict/
│   └── prediction.py
│
├── dashboard/
│   ├── diagnose_weighting.py
│   ├── repair_dashboard.py
│   ├── app.js
│   ├── index.html
│   └── style.css
│
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_integration.py
│   └── test_tasks.py
├── examples/
│   ├── api_config.json
│   └── api_sample.csv
├── .github/
│   └── workflows/
│       └── pytests.yml
│
├── migrations/
│   ├── env.py
│   └── versions/          # DBスキーマの変更履歴
├── alembic.ini
│
├── research.py              # 研究用実行スクリプト
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── README.md
└── pytest.ini
```

## API仕様

本システムでは、REST APIを通じて因果推論分析を実行できます。
POSTで受付結果を返し、GETで状態と分析結果を取得する

### 因果効果推定API

CSVデータをアップロードし、セグメンテーション・AIPW・DR-CDFによる分析結果を取得します。

### エンドポイント

```
POST /api/estimate
GET  /api/jobs/{job_id}
```

### リクエスト

**Content-Type**

```
multipart/form-data
```

## 非同期分析APIの使い方

分析にはCSVファイルと分析設定JSONを使用します。分析処理はバックグラウンドで実行されます。

1. `POST /api/estimate` にCSVファイルと設定JSONを送信します。
2. 受付レスポンスの `job_id` を控えます。
3. `GET /api/jobs/{job_id}` を呼び出して状態と結果を確認します。

受付時は `202 Accepted` と、次の形式のJSONが返ります。

```json
{
  "job_id": "返されたジョブID",
  "status": "queued"
}
```
分析タスクの終了時（成功・失敗を問わず）、またはstaleジョブの回復時に、アップロードされたCSVファイルは共有ストレージから削除されます。ジョブ情報と分析結果（失敗時はエラー情報）はデータベースに保持されます。同じジョブを再実行する場合は、CSVを再アップロードしてください。

**パラメータ**

| パラメータ | 型 | 説明 |
|------------|----|------|
| file | CSVファイル | 分析対象のデータセット |
| config | JSON文字列 | 処置・outcome・segment・交絡変数・欠損処理の設定 |

| 項目 | ルール |
|---|---|
| `treatment.mode` | `binary_column` または `quantile` |
| `quantile` | `0 < quantile < 1`の有限値 |
| `treated_when` | `ge` / `gt` / `le` / `lt` |
| `outcome.levels` | 2件以上、重複なし。文字列も可 |
| `outcome.scores` | levelsと同数、有限値、昇順 |
| `covariates.columns` | 1件以上、重複なし |
| `categorical_columns` | `columns`の部分集合、重複なし |
| 列の役割 | outcome・segment・treatment・covariatesで重複不可 |
| `missing.strategy` | `drop` / `zero` / `fill` |
| `fill_values` | `strategy: "fill"`の場合のみ指定可。交絡変数のみ対象 |
| `split_random_state` | 設計用・推定用データの分割に使う乱数シード：`123` 。指定可能範囲は`0`〜`4294967295`|

| strategy | 動作 |
|---|---|
| `drop` | 必須列に欠損がある行を分析対象から除外 |
| `zero` | 交絡変数だけを0で補完し、その他の必須列の欠損行は除外 |
| `fill` | `fill_values`で指定した交絡変数だけを列別の値で補完 |

### リクエスト例

```json
{
  "schema_version": "1",
  "treatment": {
    "mode": "quantile",
    "source_column": "exposure_score",
    "quantile": 0.5,
    "treated_when": "ge"
  },
  "outcome": {
    "column": "recommendation",
    "levels": ["low", "middle", "high"],
    "scores": [1.0, 2.0, 3.0]
  },
  "segment": {
    "column": "expectation",
    "missing_values": []
  },
  "covariates": {
    "columns": ["age", "region"],
    "categorical_columns": ["region"]
  },
  "missing": {
    "strategy": "drop"
  },
  "split_random_state": 123
}
```

### レスポンス

分析完了後のGETレスポンス例

```json
{
  "job_id": "返されたジョブID",
  "status": "succeeded",
  "input_filename": "sample.csv",
  "result": {
  "segment": {
    "cut1": 1.0,
    "cut2": 2.0
  },
  "ate": [
    {
      "cls": 0,
      "clsnum": 120,
      "ate": 0.01,
      "se": 0.05,
      "ci_low": -0.088,
      "ci_high": 0.108
    }
  ],
  "drcdf": [
    {
      "seg": 0,
      "c": 0,
      "threshold": "low",
      "F1_dr": 0.4,
      "F0_dr": 0.5,
      "tau_c": -0.1,
      "se_c": 0.05,
      "ci_low": -0.198,
      "ci_high": -0.002
    }
  ],
  "hei": null,
  "split_random_state": 123
  },
  "error_message": null,
  "created_at": "日時",
  "finished_at": "日時"
}
```

### レスポンス項目

| 項目 | 説明 |
|------|------|
| segment | 推定されたセグメント境界 |
| ate | セグメントごとの平均処置効果（ATE） |
| drcdf | 処置あり・なしの潜在アウトカムの累積分布とその差で、threshold はアウトカムの水準を表す |
| hei | 現行APIでは未計算のため`null` |
| split_random_state | 設計用・推定用データの分割に実際に使った整数シードで既定値は `123` ||

### エラーレスポンス

| ステータス | 内容 |
|---|---|
| 404 | `GET /api/jobs/{job_id}` で指定したジョブが見つからない |
| 422 | `config`の欠落、JSON不正、schema不正、列の役割重複など |
| 500 | 想定外のサーバ内部エラー |
| 503 | Redisなどに接続できず、分析ジョブをCeleryのキューに登録できない |

## LightGBM予測API

因果効果推定とは独立して、LightGBMによる数値回帰と順序カテゴリ予測を実行できます。学習はCeleryの非同期ジョブで実行されます。

### エンドポイント

```text
POST /api/prediction/train
GET  /api/prediction/jobs/{job_id}
POST /api/prediction/models/{model_id}/predict
```

`POST /api/prediction/train`にはCSVファイルと設定JSONを`multipart/form-data`で送信します。

数値目的変数の場合は`target_levels`と`target_scores`を省略します。順序カテゴリの場合は、CSVにある値と数値スコアを同じ順序の配列で指定します。特徴量に含まれるカテゴリ列は`categorical_columns`に指定してください。

受付時のレスポンス:

```json
{
  "job_id": "返されたジョブID",
  "status": "queued"
}
```

- 数値回帰では MAE・RMSE・R² を返します。
- 順序カテゴリでは MAE・RMSE・正解率・平均再現率などを返します。
- 現行コードでは平均値ベースラインを返していません。

学習成功後は、`POST /api/prediction/models/{model_id}/predict`にJSON形式の`records`（最大1,000行）を渡すと、同じ順序の予測値を返します。各行には学習時に指定した特徴量をすべて含めてください。順序カテゴリを数値化して学習した場合、予測値もそのスコア尺度で返ります。

```json
{
  "records": [
    {"age": 35, "region": "east"},
    {"age": 48, "region": "west"}
  ]
}
```

学習完了後のレスポンスには、model_id、metrics、feature_importance が含まれます。特徴量重要度は、評価データの特徴量をシャッフルした際のMAE増加量で算出します。
この重要度は予測への寄与を示す指標で、因果効果を示すものではありません。評価は独立した行を想定したランダム分割です。時系列データや同一対象の複数行がある場合は、実運用に合わせた分割方法を別途設定してください。

次の JSON を `predict_config.local.json` として保存します。`examples/api_sample.csv` の列に対応する順序カテゴリの例です。

```json
{
  "target_column": "recommendation",
  "feature_columns": ["age", "region"],
  "categorical_columns": ["region"],
  "target_levels": ["low", "middle", "high"],
  "target_scores": [1.0, 2.0, 3.0],
  "random_state": 123
}
```

リポジトリの `examples/predict_config.json` には複数の JSON オブジェクトがあるため、そのまま一つの設定として送れません。上の例から必要な設定を保存してください。

```powershell
curl.exe -X POST "http://localhost:8080/api/prediction/train" `
  -F "file=@examples/api_sample.csv" `
  -F "config=<predict_config.local.json"
```

返されたジョブ ID で学習状態を確認します。

```powershell
$jobId = Read-Host '予測学習のジョブID'
$job = Invoke-RestMethod "http://localhost:8080/api/prediction/jobs/$jobId"
$job | ConvertTo-Json -Depth 15
```

`status` が `succeeded` になったら `result.model_id` を使って予測できます。まだ実行中なら、完了後に GET を再実行してください。

```powershell
if ($job.status -ne 'succeeded') { throw '学習の完了状態を確認してください。' }
$modelId = $job.result.model_id
$body = @{ records = @(@{ age = 35; region = 'Kanto' }) } | ConvertTo-Json -Depth 5
Invoke-RestMethod -Method Post `
  -Uri "http://localhost:8080/api/prediction/models/$modelId/predict" `
  -ContentType 'application/json' -Body $body
```

各行には学習時の特徴量をすべて含めます。

順序カテゴリを扱う場合は `target_levels` と `target_scores` を両方指定します。学習では水準ごとの数値差を使わず、各水準の境界で「この水準より上か」をLightGBMの二値分類器で学習し、累積確率から順序クラスを予測します。`target_scores` は予測結果を返す数値への対応付けに使います。したがって予測値は指定した水準のいずれかになり、`mae` と `rmse` は水準間の段階数、`accuracy` は水準の一致率を表します。

順序カテゴリの評価結果には、`confusion_matrix` と `per_class_recall` も含まれます。混同行列の `labels` が行・列の順序で、行は実際の水準、列は予測した水準です。`per_class_recall` は各水準について、実際にその水準だった件数 (`support`) と、そのうち正しく予測した割合 (`recall`) を返します。評価用データにその水準が含まれない場合、`recall` は `null` になります。

`target_levels` と `target_scores` を省略した場合、目的変数を数値として通常のLightGBM回帰を行います。

### 水準別の重み付け比較

順序カテゴリの予測では、以下の重み指数を比較します。

- 0.0　重みなし
- 0.5　水準の件数に応じた重み付け

学習データ内の層化交差検証で平均再現率を優先し、
同点の場合はMAEで採用モデルを選択します。

評価結果には重みなし・重み付きの両モデルの
混同行列と水準別再現率が含まれます。

保存先は `metrics.weighting_comparison.holdout` です。
受付後にCSVの列不足などで分析に失敗した場合、HTTPエラーではなく、`GET /api/jobs/{job_id}`の`status`が`failed`となり、`error_message`に理由が設定されます。

## テスト

### テスト環境の準備（Windows / PowerShell）

開発用ライブラリをインストールし、テスト用のPostgreSQL接続URLを設定します。

```powershell
python -m pip install -r requirements-dev.txt
$env:DATABASE_URL = Read-Host 'テスト用PostgreSQLの接続URL'
```

### テストの実行
```bash
python -m pytest
```

カバレッジを確認する場合：

```bash
python -m pytest --cov=app --cov=workspace --cov-report=term-missing
```

## 推定フロー

本システムでは、CSVデータを入力として受け取り、前処理から因果効果推定までを一連のパイプラインとして実行します。

```text
CSV読み込み・入力検証
    ↓
前処理
    ↓
処置群・対照群の割合を保って2分割
    ↓
設計用データでセグメント境界を選択
    ↓
選択した境界を前処理後の全行に適用
    ↓
全行を使ってAIPW・DR-CDFを推定
    ↓
JSONを返す（HEIはnull）
```

### 各処理の概要

| 処理 | 内容 |
|------|------|
| データ読み込み | アップロードされたCSVファイルを読み込む |
| 入力検証 | 必須列の存在を確認する |
| 前処理 | 学習用データ(X・A・Y)を作成する |
| セグメンテーション | セグメント境界を推定する |
| AIPW | 平均処置効果（ATE）を推定する |
| DR-CDF | 処置あり・なしの潜在アウトカムの累積分布と、その差を水準の閾値ごとに推定します。 |
| レスポンス生成 | APIレスポンス(JSON)を生成する |

## 技術スタック

| 分類 | 使用技術 |
|------|----------|
| 言語 | Python 3 |
| Webフレームワーク | FastAPI |
| データ処理 | Pandas, NumPy |
| 機械学習 | scikit-learn, LightGBM |
| 因果推論 | AIPW, DR-CDF |
| 可視化 | Matplotlib |
| データ検証 | Pydantic |
| 非同期処理 | Celery, Redis |
| データベース | PostgreSQL, SQLAlchemy |
| マイグレーション | Alembic |
| APIドキュメント | Swagger UI（OpenAPI） |
| コンテナ | Docker |
| バージョン管理 | Git / GitHub |
| データベース | PostgreSQL |
| ORM・DBアクセス | SQLAlchemy |
| DBマイグレーション | Alembic |
| 非同期ジョブ | Celery |
| メッセージブローカー | Redis |
| 複数サービス起動 | Docker Compose |

### 使用技術の役割

- **FastAPI**：CSVアップロードおよび分析APIの提供
- **Pandas / NumPy**：データ前処理
- **scikit-learn**：特徴量変換・学習処理
- **AIPW / DR-CDF**：因果効果・分布効果の推定
- **Docker**：実行環境のコンテナ化
- **pytest / pytest-cov**：単体テスト・統合テスト・カバレッジ計測
- **GitHub Actions**：pushおよびpull request時の自動テスト

## 研究アルゴリズム

本プロジェクトでは、解釈性を重視した因果セグメンテーション手法を実装しています。
分析は以下の流れで実行されます。

```text
CSV
 ↓
Segmentation
 ↓
Cross-fitting
 ↓
AIPW
 ↓
DR-CDF
 ↓
HEI
```

詳細の説明は以下の通りです。

1. **セグメンテーション**
   - 説明変数を基に対象をセグメントへ分類
   - セグメント境界を最適化

2. **AIPW（Augmented Inverse Probability Weighting）**
   - セグメントごとの平均処置効果（ATE）を推定
   - 二重ロバスト性を持つ推定手法

3. **DR-CDF**
   - 処置あり・なしの潜在アウトカムの累積分布を推定
   - 水準の閾値ごとに両者の差を評価

4. **HEI（Heterogeneity Evaluation Index）**
   - セグメント間の異質性を定量評価
   - 提案手法と比較手法の性能比較に利用
   - **研究用スクリプトの処理・実験結果であり、現行APIでは計算しない**

5. **セグメント選択と効果推定のデータ分割**
   - 分析データは処置群・対照群の割合を保って2分割します。設計用データで、アウトカムを使わずにセグメント境界を選択
   - 分割には固定乱数シードを使用するため、同じ入力データと設定であれば分割を再現

## 評価結果

- 本研究では、提案手法の有効性を評価するため、既存手法である Causal Clustering と比較を行いました。同一データセット・同一評価指標（ATE、DR-CDF、HEI、SMD、ESS）を用いて性能を比較しています。
- 以下は、本リポジトリで使用したデータセットおよび設定における実験結果です。
他のデータセットや条件でも同じ結果を保証するものではありません。

評価指標

- Average Treatment Effect (ATE)
- DR-CDF
- Heterogeneity Evaluation Index (HEI)
- Standardized Mean Difference (SMD)
- Effective Sample Size (ESS)

### 分析例

- ATE推定結果
![ATE](png/ateput.png)

- DR-CDF

![DR-CDF正確性](png/正確性.png)

![DR-CDF更新頻度](png/更新頻度.png)

![DR-CDF豊富さ](png/豊富さ.png)

![DR-CDF詳細さ](png/詳細さ.png)

### 比較結果

- HEI

![HEI](png/HEI.png)

- セグメント境界

##### 正確性
| Segment | Treated ($n_1$) | Control ($n_0$) | Max SMD ↓ | Extreme PS Rate ↓ | ESS Ratio ↑ |
|:-------:|----------------:|----------------:|----------:|------------------:|------------:|
| 0 | 39 | 502 | 0.276 | 0.218 | 0.683 |
| 1 | 84 | 257 | 0.377 | 0.012 | 0.228 |
| 2 | 285 | 158 | 0.086 | 0.002 | 0.744 |

##### 更新頻度
| Segment | Treated ($n_1$) | Control ($n_0$) | Max SMD ↓ | Extreme PS Rate ↓ | ESS Ratio ↑ |
|:-------:|----------------:|----------------:|----------:|------------------:|------------:|
| 0 | 51 | 490 | 0.129 | 0.100 | 0.784 |
| 1 | 101 | 240 | 0.065 | 0.000 | 0.937 |
| 2 | 307 | 136 | 0.110 | 0.002 | 0.870 |

##### 豊富さ
| Segment | Treated ($n_1$) | Control ($n_0$) | Max SMD ↓ | Extreme PS Rate ↓ | ESS Ratio ↑ |
|:-------:|----------------:|----------------:|----------:|------------------:|------------:|
| 0 | 62 | 479 | 0.148 | 0.067 | 0.693 |
| 1 | 134 | 207 | 0.053 | 0.000 | 0.923 |
| 2 | 349 | 94 | 0.129 | 0.000 | 0.954 |

##### 詳細さ
| Segment | Treated ($n_1$) | Control ($n_0$) | Max SMD ↓ | Extreme PS Rate ↓ | ESS Ratio ↑ |
|:-------:|----------------:|----------------:|----------:|------------------:|------------:|
| 0 | 56 | 485 | 0.131 | 0.081 | 0.800 |
| 1 | 108 | 233 | 0.072 | 0.000 | 0.948 |
| 2 | 332 | 111 | 0.097 | 0.007 | 0.902 |

提案手法は、Causal Clusteringと同等またはそれ以上の異質性を示しつつ、特徴量に基づく単純なセグメント境界を用いることで、高い解釈性を維持しています。

## 前提と制約

本プロジェクトの推定結果は、以下の仮定に依存します。

- 測定されていない交絡因子が存在しないこと
- 各対象が処置群・対照群のどちらにもなり得ること
- 対象間で処置の干渉がないこと
- 傾向スコアモデルまたはアウトカムモデルが適切に指定されていること


分析データを処置群・対照群の割合を保って2分割し、設計用データでセグメント境界を選択します。選択した境界を前処理後の全行に適用し、全行を用いてATEとDR-CDFを推定します。信頼区間には、データ分割や境界選択をやり直した場合の変動は含まれません。