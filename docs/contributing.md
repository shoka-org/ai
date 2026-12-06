# 執筆ガイド

このドキュメントは、本文を書く・直す人のための詳しい手引きです。概要は [CONTRIBUTING.md](../CONTRIBUTING.md) を参照してください。

## リポジトリの構成

```text
contents/
  ja/                  日本語版の本文（1 ファイル = 1 章）
docs/                  執筆ガイド・引用ガイド・ガバナンス
figs/                  図版（本文から相対パスで参照）
publication/           印刷版・電子書籍版の生成設定（準備中）
scripts/               検査などの補助スクリプト
tests/                 scripts/ のテスト
```

## 章ファイル

- ファイル名は `NN-slug.md`（2 桁の数字 + 英小文字とハイフン）。数字が章の順序になります。
  例: `02-cells-and-genomes.md`
- ファイルの先頭に `# 章タイトル` を 1 つだけ書きます。frontmatter は使いません。
- 節は `##`、小節は `###` を使います。
- 新しい章を加えるときは、先に Issue で章立てについて合意してください（[まえがき](../contents/ja/00-preface.md) の「本書の構成」を参照）。

これらの規則は [Shoka のサイト](https://shoka-org.github.io/ai/) が本文を取り込む際の前提にもなっています。

## 参考文献と引用

文献は Markdown の脚注（`[^key]`）で示します。書式・必須項目・文献の選び方は [引用ガイド](citations.md) にまとめています。

```markdown
…という報告がある。[^smith2024-review]

[^smith2024-review]: （引用ガイドの書式に従った書誌情報）
```

引用ガイドは本の方針の一部で、Issue での議論を経て変えられます。

## 図版

- `figs/` に置き、本文から相対パス（例: `![説明](../../figs/example.svg)`）で参照します。
- できるだけ SVG で作成し、元データや作成方法を Pull Request に書いてください。
- 他者の図の転載はできません（CC0 と両立しないため）。

## 検査

```bash
node scripts/check-contents.mjs   # ファイル名・H1・相対リンク・脚注の対応の検査
node --test                # 検査スクリプト自体のテスト
```

Pull Request では GitHub Actions が同じ検査を実行します。

## 文体

- 常体（だ・である調）で書きます。
- 専門用語は初出時に説明し、必要に応じて英語を併記します。例: 汎化（generalization）
- 略語は初出時に正式名称を併記します。例: 大規模言語モデル（large language model, LLM）
