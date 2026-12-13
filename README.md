# AI

**『AI』** は、知能とは何かから、機械学習・深層学習・生成 AI、安全性と応用までを体系的に扱うオープンソース教科書です。誰でも読めて、誰でも編集に参加できます。
[Shoka（書架）](https://shoka-org.github.io/) に並ぶ一冊です。

- 読む: https://shoka-org.github.io/ai/
- 本文: [`contents/ja/`](contents/ja/)
- 状態: **初稿**（全 13 章に AI による出典つきの初稿あり。専門家の査読待ち）

## Overview

この本は、Git を使って共同で書く教科書プロジェクトです。本文は Markdown で書かれ、変更はすべて Issue と Pull Request を通して公開の場で議論・記録されます。

技術書ではなく、分野全体の大枠を体系的に引ける教科書を目指します。章立て（骨格）はなるべく安定させ、各節の内容（細部）は新しい知見に合わせて更新していきます。AI は進展の速い分野です。確立した知見、議論の分かれる見解、将来の予測を区別して書きます。

章立てのたたき台は [まえがき](contents/ja/00-preface.md) の「本書の構成」にあります（第1章は [知能とは何か](contents/ja/01-what-is-intelligence.md)）。

## 対象読者

- 情報科学・工学・数理科学を学びはじめた学生
- 自然科学・医学・人文社会科学などの分野から AI を使う・研究する人
- AI という分野の全体像を体系的に知りたいと考えた人

高校数学（微分積分・ベクトル・確率）程度を前提とし、大学で学ぶ数学は第2章「基礎」で必要な範囲を説明する方針です。詳しくは [まえがき](contents/ja/00-preface.md) を参照してください。

## 編集と Pull Request

最も中心的な貢献は、本文の執筆と改訂です。標準的な **Issue → fork → Pull Request → レビュー → マージ** の流れで進めます。

1. 誤り・分かりにくい箇所・加えたい内容を [Issue](https://github.com/shoka-org/ai/issues) で共有する（テンプレートあり）。
2. fork して `contents/ja/` を編集し、根拠となる文献を脚注（`[^key]`）で示す（[引用ガイド](docs/citations.md)）。
3. `node scripts/check-contents.mjs` で書式を確認する。
4. テンプレートに沿って Pull Request を送る。

科学的・技術的な記述には、必ず検証できる出典を添えてください。手順の詳細は [CONTRIBUTING.md](CONTRIBUTING.md) と [docs/contributing.md](docs/contributing.md) にあります。

### リポジトリの構成

```text
.github/          Issue / Pull Request テンプレート、CI
contents/ja/      日本語版の本文（1 ファイル = 1 章）
docs/             執筆ガイド・引用ガイド・ガバナンス
figs/             図版
publication/      印刷版・電子書籍版の生成設定（準備中）
scripts/          検査スクリプト
tests/            scripts/ のテスト
```

## 貢献者のクレジット

本文の執筆だけでなく、さまざまな貢献がこの本を支えます。

- 本文の執筆・改訂、文献調査
- 専門分野からの査読
- 図版の作成
- 翻訳
- Issue と Pull Request の整理
- サイトや執筆ツールの開発

すべての貢献は Git の履歴と Pull Request に公開で記録されます（仮名での参加も可能です）。
コミットに表れない貢献（査読、図版の監修など）も、Pull Request や Issue で明記して記録します。
印刷版・電子書籍版を作る際には、これらの記録をもとに謝辞を作成します。

## ガバナンス

当面は shoka-org のメンテナーが運営し、継続的な貢献者をレビュアー・メンテナーとして迎えながら、段階的にコミュニティへ運営を開いていきます。
変更の規模に応じた承認ルールや、意見が分かれたときの決め方は [docs/governance.md](docs/governance.md) にまとめています。

## 引用方法

[CITATION.cff](CITATION.cff) を用意しています（GitHub の「Cite this repository」からも利用できます）。BibTeX の例:

```bibtex
@book{shoka_ai,
  title     = {AI},
  author    = {{The Shoka AI Contributors}},
  publisher = {Shoka},
  url       = {https://github.com/shoka-org/ai},
  note      = {Open-source textbook, accessed YYYY-MM-DD}
}
```

継続的に改訂されるため、引用時にはアクセス日、可能であればコミットのハッシュを記録してください。

## ライセンス

このリポジトリの本文・図版・ドキュメントを含むすべての内容は、特に明記がない限り [CC0 1.0 Universal](LICENSE) のもとでパブリックドメインに提供されます。
翻訳や改変を含め、許可を得ずに自由に利用できます。出典表示の義務はありませんが、[引用方法](#引用方法) に沿って出典を示してもらえると助かります。

貢献することで、その貢献が CC0 1.0 のもとで提供されることに同意したものとみなします。
