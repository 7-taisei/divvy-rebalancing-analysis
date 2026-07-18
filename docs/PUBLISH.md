# GitHub への公開手順

このリポジトリは git 初期化済み・コミット済みの状態で受け渡す。公開までは次の 3 手順。

## 1. GitHub 上でリポジトリを作る

https://github.com/new で `divvy-rebalancing-analysis` を作成する。
Public を選び、README・.gitignore・License は「追加しない」（ローカルに既にあるため）。

## 2. push する

```bash
cd divvy-rebalancing-analysis
git remote add origin git@github.com:<your-account>/divvy-rebalancing-analysis.git
git push -u origin main
```

HTTPS を使う場合は remote の URL を `https://github.com/<your-account>/divvy-rebalancing-analysis.git` にする。

## 3. 公開後にやっておくこと

- README 冒頭のクローン URL の `<your-account>` を自分のアカウント名に置換して commit
- リポジトリの About 欄に一行説明とトピック（`data-analysis` `bike-sharing` `optimization` `python`）を設定
- 実データで `scripts/run_all.py` を一度回し、`reports/` の地図 HTML のスクリーンショットを README に貼ると見栄えが大きく変わる（画像は `docs/img/` に置く）

## note 等で紹介する場合

記事からリポジトリへ、リポジトリの README から記事へ相互リンクを張ると、
どちらから来た読者も全体像に辿り着ける。記事側は「元レポート → 穴の自覚 → 拡張」
という順で書くと、このリポジトリの構成とそのまま対応する。
