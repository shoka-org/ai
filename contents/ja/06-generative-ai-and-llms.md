# 生成AIと大規模言語モデル

<!-- MAGI -->
> この章の本文は AI（MAGI）が出典をもとに書いた初稿で、専門家の査読はまだ受けていません。誤りや古くなった記述は、出典を添えた Issue または Pull Request で指摘してください。
> 本章は進展の特に速い分野を扱います。個別のモデルや製品よりも、それらに共通する仕組みと考え方を重視して書いています。

## この章で扱うこと

機械はどのようにして文章・画像・音声を生成し、言語を扱えるようになったのか。

従来の機械学習の多くは、入力を分類したり数値を予測したりする**識別**のためのものであった。
これに対して**生成 AI**（generative AI）は、文章・画像・音声・動画・プログラムなど、新しいデータそのものを作り出す。
その中心にあるのが、大量の文章で学習した**大規模言語モデル**（large language model, LLM）である。

本章では、まずデータを生成するモデルの主な種類を整理する。
次に、大規模言語モデルがどのように作られるか、すなわち事前学習、指示チューニングと人間のフィードバックからの学習を説明する。
続いて、言語モデルの使い方として、文脈内学習とプロンプト、検索拡張とツール利用、複数の種類のデータを扱うマルチモーダルモデルを扱う。
最後に、幻覚（もっともらしい誤り）をはじめとする限界と課題をまとめる。

## 生成モデル（自己回帰・VAE・GAN・拡散モデル）

### 生成モデルとは

**生成モデル**は、データがどのような分布から生じているかを学び、その分布から新しいサンプルを作り出すモデルである（第4章参照）。
画像や文章のような高次元のデータの分布は非常に複雑であり、それをどのように表し、どのように学習するかによって、いくつかの方式に分かれる。

| 方式 | 考え方 | 主な用途 |
| --- | --- | --- |
| 自己回帰モデル | データを順番に、前の部分から次の部分を予測して生成する | 文章、音声、プログラム |
| 変分オートエンコーダ（VAE） | データを潜在変数に圧縮し、そこから復元する確率モデルを学ぶ | 表現学習、拡散モデルの部品 |
| 敵対的生成ネットワーク（GAN） | 生成する側と見破る側を競わせる | 画像の生成・変換 |
| 拡散モデル | 雑音を少しずつ取り除く過程を学ぶ | 画像、動画、音声 |

### 自己回帰モデル

**自己回帰モデル**は、データを要素の並びとみなし、それまでの要素から次の要素の確率分布を予測することを繰り返して生成する。
文章であれば、「今日は天気が」の次に「良い」が来る確率を予測し、そこから一つを選び、また次を予測する。
大規模言語モデルはこの方式の代表である。
音声の波形を一つずつ生成する WaveNet も、自己回帰モデルの一例である（第7章参照）[^vandenoord2016]。

### 変分オートエンコーダ

キングマとウェリングの**変分オートエンコーダ**（VAE）は、データを低次元の潜在変数で表す確率モデルを、ニューラルネットワークで効率よく学習する方法である[^kingma2014]。
潜在変数の空間でなめらかに点を動かすと、生成されるデータも滑らかに変化する。

### 敵対的生成ネットワーク

グッドフェローらの**敵対的生成ネットワーク**（GAN）は、データを生成するネットワーク（生成器）と、本物のデータと生成されたデータを見分けるネットワーク（識別器）を競わせて学習させる[^goodfellow2014]。
生成器は識別器をだませるように、識別器はだまされないように学ぶことで、生成されるデータは本物に近づいていく。
GAN は高精細な顔画像の生成などで大きな成果を上げたが、学習が不安定になりやすいという問題があった。

### 拡散モデル

**拡散モデル**は、データに少しずつ雑音を加えて最終的に完全な雑音にする過程を考え、その逆、すなわち雑音から少しずつ雑音を取り除いてデータを復元する過程をニューラルネットワークに学ばせる[^sohldickstein2015][^ho2020]。
生成するときは、純粋な雑音から出発し、学習した雑音除去を繰り返し適用する。
ホーらの研究によって高品質な画像が生成できることが示され[^ho2020]、学習が安定していることもあって、画像生成の主流となった。
ロンバッハらは、画像そのものではなく、オートエンコーダで圧縮した潜在空間で拡散を行うことで計算量を大きく減らし、文章から画像を生成するモデルの普及につながった[^rombach2022]。

## 大規模言語モデルの事前学習

### 次の単語の予測

大規模言語モデルは、大量の文章を使って、文章の続きを予測するように学習した自己回帰モデルである。
文章は**トークン**（単語や、単語をさらに細かく分けた断片）の列に分割され、モデルは、それまでのトークンから次のトークンの確率分布を予測する。
損失関数は、正解のトークンに対する交差エントロピーである（第2章参照）。
人手のラベルを必要としない自己教師あり学習（第4章参照）であるため、インターネット上の文章、書籍、プログラムなど、膨大なデータを使える。

### Transformer と規模の拡大

現在の大規模言語モデルのほとんどは、Transformer（第5章参照）[^vaswani2017]のデコーダ部分を何十層も重ねた構造をもつ。
2018 年以降、文章の一部を隠して当てる BERT[^devlin2019] や、次の単語を予測する GPT 系のモデルなどが、事前学習した表現を多くの言語処理の課題に転用することで、従来の方法を大きく上回る成果を上げた。

ブラウンらの GPT-3 は、1750 億のパラメータをもち、追加の学習をしなくても、指示と少数の例を与えるだけで多様な課題をこなせることを示した[^brown2020]。
モデルを大きくするほど性能が予測可能な形で向上するというスケーリング則（第5章参照）[^kaplan2020][^hoffmann2022]が、規模の拡大を後押しした。

### 何が学ばれているのか

次の単語を正確に予測するには、文法だけでなく、世界についての知識、文脈の理解、ある程度の推論が必要になる。
このため、単純な予測の課題で学習したモデルが、翻訳、要約、質問応答、プログラムの作成などの多様な能力を獲得すると考えられている。
ただし、それが人間と同じ意味での「理解」なのかについては、議論が続いている（第8章「意味と理解をめぐる議論」参照）。

### 学習データの課題

事前学習のデータには、誤った情報、偏見、有害な内容、著作物、個人情報が含まれうる。
データの選び方と前処理は、モデルの性能と安全性を大きく左右する。
学習データの出所と内容を記録し公開することの重要性も指摘されている（第12章参照）[^gebru2021]。

## 指示チューニングと人間のフィードバックからの学習

### 事前学習だけでは足りない

事前学習を終えたモデルは、文章の続きを書くことはできても、人間の指示に従って役に立つ応答を返すとは限らない。
質問に対して別の質問を並べたり、有害な内容を生成したりすることもある。
そこで、事前学習の後に、モデルを人間の意図に沿わせるための追加の学習が行われる。
これは**アラインメント**（第12章参照）の実践的な手段の一つである。

### 指示チューニング

**指示チューニング**（instruction tuning）は、「指示」と「望ましい応答」の組からなるデータで、モデルを追加学習（ファインチューニング）させる方法である。
多様な課題の指示で学習させることで、学習に含まれていない新しい指示にも従えるようになる。

### 人間のフィードバックからの強化学習

望ましい応答を人間がすべて書くのは手間がかかり、「よい応答」の基準を明示的に書き下すのも難しい。
そこで、人間が複数の応答を比べてどちらがよいかを判断し、その判断から学ぶ方法が使われる。
これを**人間のフィードバックからの強化学習**（reinforcement learning from human feedback, RLHF）と呼ぶ[^christiano2017]。

オウヤンらは、この方法を言語モデルに適用し、次の三段階で学習させた[^ouyang2022]。

1. 人間が書いた望ましい応答で、モデルを教師ありでファインチューニングする。
2. 人間が応答の組を比べた結果から、応答のよさを点数化する**報酬モデル**を学習する。
3. 報酬モデルの点数が高くなるように、強化学習（第9章参照）で言語モデルを最適化する。

その結果、パラメータ数がはるかに少ないモデルでも、人間の評価ではより大きなモデルより好まれる応答を返すようになった[^ouyang2022]。

### 発展

RLHF の手順を簡単にするため、報酬モデルと強化学習を使わずに、人間の好みのデータから直接言語モデルを最適化する方法（DPO）も提案されている[^rafailov2023]。
また、バイらは、人間がすべての判断をする代わりに、あらかじめ定めた原則（憲法）に照らしてモデル自身に応答を批評・修正させ、それを学習に使う方法（Constitutional AI）を提案した[^bai2022]。
これらの方法は、何を「望ましい」とするかの基準を誰がどう決めるのかという問いも提起している（第12章参照）。

## 文脈内学習とプロンプト

### 文脈内学習

大規模言語モデルの重要な性質の一つが、**文脈内学習**（in-context learning）である[^brown2020]。
モデルのパラメータを変えなくても、入力の中に課題の説明やいくつかの例を書くだけで、その課題をこなせるようになる。

- **ゼロショット**: 例を与えず、指示だけで課題を行う。
- **フューショット**: 少数の例（入力と出力の組）を示してから、新しい入力を与える。

GPT-3 の論文は、モデルが大きくなるほど、この文脈内学習の能力が高まることを示した[^brown2020]。

### プロンプト

言語モデルへの入力を**プロンプト**と呼ぶ。
同じ課題でも、プロンプトの書き方によって結果は大きく変わる。
役割や目的、出力の形式、制約を明確に書くことが、よい結果を得るための基本である。

### 思考の連鎖と推論

ウェイらは、答えだけでなく、答えに至る途中の考えの過程を例として示すと、算数の文章題などの多段階の推論を要する課題で性能が大きく向上することを示した[^wei2022cot]。
これを**思考の連鎖**（chain-of-thought）プロンプトと呼ぶ。
その後、答える前に長い推論の過程を生成するよう強化学習で訓練したモデルも登場し、数学やプログラミングなどの課題で性能を大きく伸ばしている。
推論の過程を長く生成すれば推論時の計算量が増えるため、学習時の計算に加えて推論時の計算を増やすことで性能を上げるという方向が注目されている（第5章「スケーリング則」参照）。

## 検索拡張とツール利用

### 言語モデルの知識の限界

言語モデルの知識は、学習データに含まれていたものに限られ、学習した時点で止まっている。
また、学習データにまれにしか現れない事実は、正確に覚えていないことが多い。

### 検索拡張生成

**検索拡張生成**（retrieval-augmented generation, RAG）は、質問に関連する文書を外部のデータベースや検索エンジンから探し、それを文脈として言語モデルに与えてから答えを生成させる方法である[^lewis2020]。
モデルを再学習させずに、新しい情報や組織内の情報を使えるようになり、答えの根拠となった文書を示すこともできる。
ただし、検索された文書が誤っていたり、モデルが文書の内容を正しく使わなかったりすれば、誤った答えになりうる。

### ツール利用

言語モデルは、計算、最新の情報の取得、プログラムの実行など、苦手な作業を外部の**ツール**に任せることもできる。
シックらは、言語モデルが、どのツール（計算機、検索、翻訳など）をいつどのように呼び出すかを自ら学ぶ方法を示した[^schick2023]。
ツールを使いながら推論と行動を繰り返す枠組みは、言語モデルを使ったエージェントの基礎となっている（第9章「LLM エージェント」参照）[^yao2023]。

## マルチモーダルモデル

### 複数の種類のデータを扱う

人間は、言葉だけでなく、画像・音・動きなど、複数の感覚の情報を組み合わせて世界を理解している。
複数の種類（モダリティ）のデータを扱うモデルを**マルチモーダルモデル**と呼ぶ。

### 画像と言語を結ぶ

ラドフォードらの **CLIP** は、インターネットから集めた約 4 億組の画像と説明文を使い、対応する画像と文の表現が近くなるように学習した[^radford2021]。
その結果、学習していない種類の画像も、文章で表したカテゴリと照らし合わせるだけで分類できるようになった[^radford2021]。
こうした画像と言語の共通の表現は、文章から画像を生成するモデルや、画像について質問に答えるモデルの部品として使われている。

### 統合されたモデル

現在では、文章・画像・音声などを一つのモデルで入力として受け取り、さらに出力もできるモデルが開発されている。
画像を小さな区画（パッチ）に分けてトークンの列として扱えば、Transformer（第5章参照）で文章と同じように処理できる（第7章参照）。
文章から画像・動画・音楽を生成するモデルも、拡散モデルなどを使って急速に発展している。

## 限界と課題（幻覚など）

### 幻覚

大規模言語モデルの最もよく知られた問題が、事実と異なる内容を、もっともらしく自信をもって生成する**幻覚**（hallucination）である[^ji2023]。
存在しない論文や判例を引用する、架空の人物の経歴を作り上げる、といった例が報告されている。
言語モデルは、次に来るもっともらしいトークンを予測するように学習しているのであって、事実として正しいかどうかを直接最適化しているわけではない。
検索拡張やツールの利用、出典の明示によって幻覚を減らす工夫がなされているが、完全になくすことは難しい。
言語モデルの出力を使うときには、重要な事実を一次資料で確かめる必要がある（本書の姉妹書『科学』第14章参照）。

### 能力の評価の難しさ

ウェイらは、ある規模を超えると急に現れるように見える能力を「創発的能力」と呼んだ[^wei2022emergent]。
一方、シェーファーらは、そうした急な変化の多くは、評価指標の選び方（正解か不正解かの二値で測るなど）によって生じる見かけのものである可能性を指摘した[^schaeffer2023]。
言語モデルの能力をどう測るかは、それ自体が難しい研究課題である（第12章「評価とベンチマーク」参照）。

### 偏り・安全性・社会的影響

言語モデルは、学習データに含まれる社会的な偏見を再生産しうる。
ベンダーらは、大規模化する言語モデルについて、環境負荷、偏見、意味を理解せずに確率的にもっともらしい文を並べる性質（「確率的なオウム」）などのリスクを論じた[^bender2021]。
ほかにも、誤情報の大量生成、悪用（第12章参照）、著作権、労働への影響（第13章参照）など、生成 AI は多くの社会的な課題を提起している。

### 未解決の問い

生成 AI と大規模言語モデルについては、次のような問いが未解決のまま残されている。

- 言語モデルは、どこまで「理解」や「推論」をしていると言えるのか（第8章、第11章参照）。
- 規模の拡大を続ければ能力は伸び続けるのか、それとも新しい原理が必要なのか。
- モデルの内部で何が起きているのかを、どこまで解明できるのか（第12章「解釈可能性」参照）。
- 何を「望ましい応答」とするかの基準を、誰がどのように決めるべきか。

[^vandenoord2016]: Aäron van den Oord et al., "WaveNet: A Generative Model for Raw Audio," arXiv:1609.03499 (2016), https://arxiv.org/abs/1609.03499.

[^kingma2014]: Diederik P. Kingma and Max Welling, "Auto-Encoding Variational Bayes," in *International Conference on Learning Representations* (2014), arXiv:1312.6114, https://arxiv.org/abs/1312.6114.

[^goodfellow2014]: Ian J. Goodfellow et al., "Generative Adversarial Nets," in *Advances in Neural Information Processing Systems 27* (2014), arXiv:1406.2661, https://arxiv.org/abs/1406.2661.

[^sohldickstein2015]: Jascha Sohl-Dickstein et al., "Deep Unsupervised Learning Using Nonequilibrium Thermodynamics," in *Proceedings of the 32nd International Conference on Machine Learning* (2015), arXiv:1503.03585, https://arxiv.org/abs/1503.03585.

[^ho2020]: Jonathan Ho, Ajay Jain, and Pieter Abbeel, "Denoising Diffusion Probabilistic Models," in *Advances in Neural Information Processing Systems 33* (2020), arXiv:2006.11239, https://arxiv.org/abs/2006.11239.

[^rombach2022]: Robin Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models," in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (2022), arXiv:2112.10752, https://arxiv.org/abs/2112.10752.

[^vaswani2017]: Ashish Vaswani et al., "Attention Is All You Need," in *Advances in Neural Information Processing Systems 30* (2017), arXiv:1706.03762, https://arxiv.org/abs/1706.03762.

[^devlin2019]: Jacob Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," in *Proceedings of NAACL-HLT 2019* (2019): 4171–4186, arXiv:1810.04805, https://arxiv.org/abs/1810.04805.

[^brown2020]: Tom B. Brown et al., "Language Models Are Few-Shot Learners," in *Advances in Neural Information Processing Systems 33* (2020), arXiv:2005.14165, https://arxiv.org/abs/2005.14165.

[^kaplan2020]: Jared Kaplan et al., "Scaling Laws for Neural Language Models," arXiv:2001.08361 (2020), https://arxiv.org/abs/2001.08361.

[^hoffmann2022]: Jordan Hoffmann et al., "Training Compute-Optimal Large Language Models," arXiv:2203.15556 (2022), https://arxiv.org/abs/2203.15556.

[^gebru2021]: Timnit Gebru et al., "Datasheets for Datasets," *Communications of the ACM* 64, no. 12 (2021): 86–92, https://doi.org/10.1145/3458723.

[^christiano2017]: Paul F. Christiano et al., "Deep Reinforcement Learning from Human Preferences," in *Advances in Neural Information Processing Systems 30* (2017), arXiv:1706.03741, https://arxiv.org/abs/1706.03741.

[^ouyang2022]: Long Ouyang et al., "Training Language Models to Follow Instructions with Human Feedback," in *Advances in Neural Information Processing Systems 35* (2022), arXiv:2203.02155, https://arxiv.org/abs/2203.02155.

[^rafailov2023]: Rafael Rafailov et al., "Direct Preference Optimization: Your Language Model Is Secretly a Reward Model," in *Advances in Neural Information Processing Systems 36* (2023), arXiv:2305.18290, https://arxiv.org/abs/2305.18290.

[^bai2022]: Yuntao Bai et al., "Constitutional AI: Harmlessness from AI Feedback," arXiv:2212.08073 (2022), https://arxiv.org/abs/2212.08073.

[^wei2022cot]: Jason Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models," in *Advances in Neural Information Processing Systems 35* (2022), arXiv:2201.11903, https://arxiv.org/abs/2201.11903.

[^lewis2020]: Patrick Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," in *Advances in Neural Information Processing Systems 33* (2020), arXiv:2005.11401, https://arxiv.org/abs/2005.11401.

[^schick2023]: Timo Schick et al., "Toolformer: Language Models Can Teach Themselves to Use Tools," in *Advances in Neural Information Processing Systems 36* (2023), arXiv:2302.04761, https://arxiv.org/abs/2302.04761.

[^yao2023]: Shunyu Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models," in *International Conference on Learning Representations* (2023), arXiv:2210.03629, https://arxiv.org/abs/2210.03629.

[^radford2021]: Alec Radford et al., "Learning Transferable Visual Models from Natural Language Supervision," in *Proceedings of the 38th International Conference on Machine Learning* (2021), arXiv:2103.00020, https://arxiv.org/abs/2103.00020.

[^ji2023]: Ziwei Ji et al., "Survey of Hallucination in Natural Language Generation," *ACM Computing Surveys* 55, no. 12 (2023): 248:1–248:38, https://doi.org/10.1145/3571730.

[^wei2022emergent]: Jason Wei et al., "Emergent Abilities of Large Language Models," *Transactions on Machine Learning Research* (2022), arXiv:2206.07682, https://arxiv.org/abs/2206.07682.

[^schaeffer2023]: Rylan Schaeffer, Brando Miranda, and Sanmi Koyejo, "Are Emergent Abilities of Large Language Models a Mirage?," in *Advances in Neural Information Processing Systems 36* (2023), arXiv:2304.15004, https://arxiv.org/abs/2304.15004.

[^bender2021]: Emily M. Bender et al., "On the Dangers of Stochastic Parrots: Can Language Models Be Too Big?," in *Proceedings of the 2021 ACM Conference on Fairness, Accountability, and Transparency* (2021): 610–623, https://doi.org/10.1145/3442188.3445922.
<!-- /MAGI -->
