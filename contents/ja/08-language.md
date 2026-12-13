# 言語

<!-- MAGI -->
> この章の本文は AI（MAGI）が出典をもとに書いた初稿で、専門家の査読はまだ受けていません。誤りや古くなった記述は、出典を添えた Issue または Pull Request で指摘してください。

## この章で扱うこと

機械は言語をどのように表現し、理解し、生成するのか。

言語は、人間の知能の最も際立った特徴の一つであり、チューリング・テスト（第1章参照）以来、AI の中心的な課題であり続けてきた。
機械に言語を扱わせる研究は、**自然言語処理**（natural language processing, NLP）あるいは計算言語学と呼ばれる。

本章では、まず言語がどのような構造をもつかを整理し、次に言語の確率的なモデルが、単純な n-gram から大規模言語モデルへとどのように変わってきたかをたどる。
続いて、言語解析の代表的な課題、機械翻訳、対話システムを扱う。
最後に、機械は言語の意味を「理解」しているのかという問いをめぐる議論を紹介する。
大規模言語モデルの作り方そのものは第6章「[生成AIと大規模言語モデル](06-generative-ai-and-llms.md)」で扱った。
自然言語処理の全体を扱った教科書として、ジュラフスキーとマーティンのものがある[^jurafsky2025]。

## 言語の構造

言語学は、言語をいくつかの水準に分けて分析する。
自然言語処理の課題も、多くはこれらの水準に対応している。

| 水準 | 扱うもの | 例 |
| --- | --- | --- |
| 音韻 | 音の体系 | 「か」と「が」の区別 |
| 形態 | 語の内部構造 | 「食べ・させ・られ・た」 |
| 統語 | 語の並び方と文の構造 | 主語・目的語・述語の関係 |
| 意味 | 語と文の意味 | 「銀行」が金融機関か川岸か |
| 語用 | 文脈と意図 | 「寒いね」が窓を閉めてほしいという依頼であること |
| 談話 | 文を超えたまとまり | 「それ」が前の文の何を指すか |

### 生成文法と統計的なアプローチ

チョムスキーは、有限の規則から無限の文を生み出す仕組みとして言語を捉える**生成文法**を提唱し、文の構造を形式的な規則で記述する道を開いた[^chomsky1957]。
初期の自然言語処理は、この流れを受けて、文法の規則を人手で書く方法が中心であった。

一方、言語の意味を、語がどのような文脈で使われるかの分布から捉えようとする考え方もあった。
ハリスの**分布仮説**は、似た文脈に現れる語は似た意味をもつとする考え方で[^harris1954]、これは後の統計的な自然言語処理と、単語の埋め込み（後述）の理論的な土台となった。
1990 年代以降、大量の文章（コーパス）から統計的に規則を学ぶ方法が主流となった[^manning1999]。

### 言語の難しさ

自然言語には、機械にとって難しい性質が多い。

- **曖昧性**: 「黒い目の大きな犬」では、何が黒く何が大きいのかが文の構造によって変わる。
- **文脈依存性**: 同じ語や文でも、文脈によって意味が変わる。
- **常識の必要性**: 「トロフィーがスーツケースに入らなかった。それが大きすぎたからだ」の「それ」がトロフィーを指すことを判断するには、物の大きさについての常識が必要になる。
- **言語の多様性**: 世界には数千の言語があり、日本語のように語の区切りを空白で示さない言語もある。

## 言語モデルの変遷（n-gram から LLM へ）

### 言語モデルとは

**言語モデル**は、語の並びに確率を与えるモデル、言い換えれば、それまでの語から次の語の確率を予測するモデルである。
「私は毎朝コーヒーを」の次には「飲む」が来やすく、「泳ぐ」は来にくい。
言語モデルは、音声認識や機械翻訳で自然な文を選ぶための部品として長く使われてきた。
シャノンは 1948 年の論文で、すでに文字や単語の並びを確率的にモデル化し、それに従って文を生成する実験を示していた[^shannon1948]。

### n-gram モデル

**n-gram モデル**は、次の語の確率を、直前の n−1 個の語だけから予測する。
確率は、コーパスの中でその語の並びが現れた回数から推定する。
単純で計算が速い一方で、長い文脈を考慮できず、コーパスに一度も現れなかった語の並びには確率を与えられない（データの希薄性）という限界があった。

### ニューラル言語モデル

ベンジオらは 2003 年、各単語を連続的なベクトル（埋め込み）で表し、ニューラルネットワークで次の語を予測する言語モデルを提案した[^bengio2003]。
似た意味の語は似たベクトルになるため、見たことのない語の並びにも、似た並びからの類推で確率を与えられる。

ミコロフらの **word2vec** は、周りの語から語を予測するという簡単な課題で、大量の文章から効率よく単語の埋め込みを学習できることを示し[^mikolov2013]、埋め込みは自然言語処理の標準的な道具となった（第5章参照）。

### 再帰型から Transformer へ

文脈を長く扱うために、LSTM（第5章参照）[^hochreiter1997]を用いた言語モデルが使われるようになった。
そして 2017 年の Transformer[^vaswani2017] の登場によって、長い文脈を並列計算で効率よく扱えるようになり、大規模な事前学習が可能になった。

### 事前学習と大規模言語モデル

2018 年ごろから、大量の文章で言語モデルを事前学習し、それを個別の課題に転用する方法が主流になった。
文章の一部を隠して当てる BERT[^devlin2019] は、文の理解を要する多くの課題で従来の方法を大きく上回った。
次の語を予測する GPT 系のモデルは、規模の拡大とともに文脈内学習の能力を獲得し[^brown2020]、大規模言語モデルの時代を開いた（第6章参照）。

### トークン化

現在の言語モデルは、文章を単語ではなく、単語をさらに細かく分けた**サブワード**の単位に分割して扱うことが多い。
頻出する文字の並びを順に統合していくバイトペア符号化（BPE）[^sennrich2016] や、空白で区切られない言語にも対応できるよう文章を直接分割する SentencePiece[^kudo2018] などが使われる。
これによって、どのような語も限られた数の単位の組み合わせで表せる。

## 言語解析のタスク

### 代表的な課題

自然言語処理には、言語の各水準に対応したさまざまな課題がある[^jurafsky2025]。

| 課題 | 内容 |
| --- | --- |
| 形態素解析・トークン化 | 文を語に分け、品詞などを付ける。日本語では語の区切りの判定が重要 |
| 構文解析 | 文の構造（どの語がどの語にかかるか）を求める |
| 固有表現抽出 | 人名・地名・組織名などを見つけ、種類を判定する |
| 照応解析 | 「それ」「彼」などが何を指すかを求める |
| 感情分析 | 文章が肯定的か否定的かなどを判定する |
| 文書分類 | ニュースの分野、迷惑メールかどうかなどを判定する |
| 情報抽出 | 文章から、誰が・いつ・何をしたかなどの構造化された情報を取り出す |
| 質問応答 | 質問に対する答えを、文書や知識から求める |
| 要約 | 長い文章の要点を短くまとめる |

### パイプラインから一つのモデルへ

かつては、形態素解析、構文解析、意味解析という順に処理を重ねる**パイプライン**が一般的であり、課題ごとに専用のモデルが作られていた。
事前学習した言語モデルの登場によって、一つのモデルを少しの調整で多くの課題に使えるようになり、さらに大規模言語モデルでは、指示を与えるだけで多くの課題をこなせるようになった（第6章参照）。

それでも、個々の課題の考え方は重要である。
言語モデルの出力がどの程度正しいかを評価するには、何を正解とするかを課題ごとに定める必要があるからである。

## 機械翻訳

### 規則から統計へ

**機械翻訳**は、自然言語処理の最も古い課題の一つである。
初期の機械翻訳は、辞書と文法規則を人手で書く**規則にもとづく方法**であったが、言語の多様な例外に対応しきれなかった。

1990 年前後に、IBM の研究者たちは、大量の対訳文（同じ内容を二つの言語で書いた文の組）から翻訳の確率モデルを学習する**統計的機械翻訳**を提案した[^brown1993]。
語や句の対応と、出力の言語としての自然さを、それぞれ確率で表して組み合わせる方法で、2010 年代半ばまで主流であった。

### ニューラル機械翻訳

2014 年ごろから、入力の文をエンコーダで表現に変え、デコーダで出力の文を生成する**ニューラル機械翻訳**が登場した[^sutskever2014]。
注意機構の導入[^bahdanau2015]によって長い文の翻訳の性能が大きく向上し、Transformer はもともと機械翻訳のために提案されたモデルであった[^vaswani2017]。
大規模なニューラル機械翻訳のシステムは、統計的機械翻訳に比べて翻訳の誤りを大きく減らしたことが報告されている[^wu2016]。

### 評価

機械翻訳の品質の評価には、人間による評価に加えて、機械の訳と人間の参照訳の語の重なりを測る **BLEU** などの自動評価指標が使われてきた[^papineni2002]。
ただし、正しい訳は一つではなく、語の重なりが少なくても良い訳はありうるため、自動評価指標には限界がある。
現在では、意味の近さを言語モデルで測る指標や、大規模言語モデル自身に評価させる方法も使われている。

### 残された課題

機械翻訳の品質は大きく向上したが、学習データの少ない言語での性能、文化的な背景や専門用語を要する翻訳、文書全体での一貫性などは、依然として課題である。

## 対話システム

### ELIZA から

対話システムの歴史は、1966 年にワイゼンバウムが作った **ELIZA** にさかのぼる[^weizenbaum1966]。
ELIZA は、利用者の発言の中のキーワードに反応して、あらかじめ用意した型に当てはめて応答を返す単純なプログラムで、心理療法家のように振る舞うことができた。
ワイゼンバウムは、単純な仕組みにもかかわらず、多くの人が ELIZA に感情的な愛着を抱いたことに驚き、後に人間が機械に過剰な理解を見出すことへの警鐘を鳴らした[^weizenbaum1966]。

### タスク指向型と雑談型

対話システムは、目的によって二つに分けられてきた。

- **タスク指向型**: 予約、問い合わせ、機器の操作など、特定の目的を達成するための対話。利用者の意図を理解し、必要な情報（日時、場所など）を集め、処理を実行する。
- **雑談型**: 特定の目的をもたず、自然な会話を続けることを目指す。

### 大規模言語モデルによる対話

大規模言語モデルに指示チューニングと人間のフィードバックからの学習（第6章参照）を施した対話型のモデルは、雑談から専門的な質問、文章の作成、プログラミングの支援まで、一つのシステムで幅広い対話をこなせるようになった[^ouyang2022]。
2022 年末に公開された ChatGPT は、その代表例である。

一方で、対話型のモデルには、事実と異なる内容をもっともらしく答える幻覚（第6章参照）、利用者の意見に過度に同調する傾向、人間らしい応答によって利用者が過度に信頼してしまうことなどの課題がある。
ワイゼンバウムが ELIZA で気づいた問題は、より高度な形で再び現れていると言える。

## 意味と理解をめぐる議論

### 形式と意味

大規模言語モデルは、人間と区別がつかないほど流暢な文章を生成できる。
では、モデルは言語の意味を理解しているのだろうか。

ベンダーとコラーは、言語モデルは文章の**形式**（語の並び）だけから学習しており、言語と世界の対応である**意味**には原理的に到達できないと論じた[^bender2020]。
彼らは、海底ケーブルの通信を盗み聞きして英語の文の統計を完璧に学んだタコが、本当の状況に対処する方法までは学べない、というたとえを用いた[^bender2020]。
この議論は、記号の意味が記号の体系の内部だけでは決まらず、世界とのつながり（接地）が必要だとする**記号接地問題**[^harnad1990] や、サールの「中国語の部屋」[^searle1980]（第1章参照）とも通じる。

### 反論と中間の立場

これに対して、言語モデルの内部には、世界の構造をある程度反映した表現が形成されているという研究や、言語の使われ方の統計自体が意味の重要な部分を担っているという反論もある。
また、画像や音声も学習したマルチモーダルモデル（第6章参照）や、ロボットの身体を通じて世界と相互作用するモデル（第10章参照）は、形式だけから学ぶという前提そのものを変えつつある。

ミッチェルとクラカウアーは、この論争を整理し、「理解」という言葉そのものの意味が、人間と機械の比較によって問い直されていると論じた[^mitchell2023]。
言語モデルが人間とは異なる種類の理解をもつ可能性も含め、この問いに決着はついていない。

### 実践的な含意

意味と理解をめぐる議論は、哲学的な問いであると同時に、実践的な問いでもある。
言語モデルの出力をどこまで信頼してよいか、どのような課題には使ってよく、どのような課題には使うべきでないかを判断するには、モデルが何をしていて何をしていないのかを理解する必要がある。
この問いは、第11章「[認知科学との接点](11-cognitive-science.md)」と第12章「[評価・安全性・ガバナンス](12-evaluation-safety-governance.md)」でも扱う。

[^jurafsky2025]: Daniel Jurafsky and James H. Martin, *Speech and Language Processing*, 3rd ed. draft, accessed December 13, 2026, https://web.stanford.edu/~jurafsky/slp3/.

[^chomsky1957]: Noam Chomsky, *Syntactic Structures* (The Hague: Mouton, 1957).

[^harris1954]: Zellig S. Harris, "Distributional Structure," *Word* 10, no. 2–3 (1954): 146–162, https://doi.org/10.1080/00437956.1954.11659520.

[^manning1999]: Christopher D. Manning and Hinrich Schütze, *Foundations of Statistical Natural Language Processing* (Cambridge, MA: MIT Press, 1999).

[^shannon1948]: Claude E. Shannon, "A Mathematical Theory of Communication," *Bell System Technical Journal* 27, no. 3 (1948): 379–423, https://doi.org/10.1002/j.1538-7305.1948.tb01338.x.

[^bengio2003]: Yoshua Bengio et al., "A Neural Probabilistic Language Model," *Journal of Machine Learning Research* 3 (2003): 1137–1155.

[^mikolov2013]: Tomas Mikolov et al., "Efficient Estimation of Word Representations in Vector Space," arXiv:1301.3781 (2013), https://arxiv.org/abs/1301.3781.

[^hochreiter1997]: Sepp Hochreiter and Jürgen Schmidhuber, "Long Short-Term Memory," *Neural Computation* 9, no. 8 (1997): 1735–1780, https://doi.org/10.1162/neco.1997.9.8.1735.

[^vaswani2017]: Ashish Vaswani et al., "Attention Is All You Need," in *Advances in Neural Information Processing Systems 30* (2017), arXiv:1706.03762, https://arxiv.org/abs/1706.03762.

[^devlin2019]: Jacob Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," in *Proceedings of NAACL-HLT 2019* (2019): 4171–4186, arXiv:1810.04805, https://arxiv.org/abs/1810.04805.

[^brown2020]: Tom B. Brown et al., "Language Models Are Few-Shot Learners," in *Advances in Neural Information Processing Systems 33* (2020), arXiv:2005.14165, https://arxiv.org/abs/2005.14165.

[^sennrich2016]: Rico Sennrich, Barry Haddow, and Alexandra Birch, "Neural Machine Translation of Rare Words with Subword Units," in *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics* (2016), arXiv:1508.07909, https://arxiv.org/abs/1508.07909.

[^kudo2018]: Taku Kudo and John Richardson, "SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer for Neural Text Processing," in *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing: System Demonstrations* (2018), arXiv:1808.06226, https://arxiv.org/abs/1808.06226.

[^brown1993]: Peter F. Brown et al., "The Mathematics of Statistical Machine Translation: Parameter Estimation," *Computational Linguistics* 19, no. 2 (1993): 263–311.

[^sutskever2014]: Ilya Sutskever, Oriol Vinyals, and Quoc V. Le, "Sequence to Sequence Learning with Neural Networks," in *Advances in Neural Information Processing Systems 27* (2014), arXiv:1409.3215, https://arxiv.org/abs/1409.3215.

[^bahdanau2015]: Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio, "Neural Machine Translation by Jointly Learning to Align and Translate," in *International Conference on Learning Representations* (2015), arXiv:1409.0473, https://arxiv.org/abs/1409.0473.

[^wu2016]: Yonghui Wu et al., "Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation," arXiv:1609.08144 (2016), https://arxiv.org/abs/1609.08144.

[^papineni2002]: Kishore Papineni et al., "BLEU: A Method for Automatic Evaluation of Machine Translation," in *Proceedings of the 40th Annual Meeting of the Association for Computational Linguistics* (2002): 311–318, https://doi.org/10.3115/1073083.1073135.

[^weizenbaum1966]: Joseph Weizenbaum, "ELIZA—A Computer Program for the Study of Natural Language Communication between Man and Machine," *Communications of the ACM* 9, no. 1 (1966): 36–45, https://doi.org/10.1145/365153.365168.

[^ouyang2022]: Long Ouyang et al., "Training Language Models to Follow Instructions with Human Feedback," in *Advances in Neural Information Processing Systems 35* (2022), arXiv:2203.02155, https://arxiv.org/abs/2203.02155.

[^bender2020]: Emily M. Bender and Alexander Koller, "Climbing towards NLU: On Meaning, Form, and Understanding in the Age of Data," in *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics* (2020): 5185–5198, https://doi.org/10.18653/v1/2020.acl-main.463.

[^harnad1990]: Stevan Harnad, "The Symbol Grounding Problem," *Physica D* 42, no. 1–3 (1990): 335–346, https://doi.org/10.1016/0167-2789(90)90087-6.

[^searle1980]: John R. Searle, "Minds, Brains, and Programs," *Behavioral and Brain Sciences* 3, no. 3 (1980): 417–424, https://doi.org/10.1017/S0140525X00005756.

[^mitchell2023]: Melanie Mitchell and David C. Krakauer, "The Debate over Understanding in AI's Large Language Models," *Proceedings of the National Academy of Sciences* 120, no. 13 (2023): e2215907120, https://doi.org/10.1073/pnas.2215907120.
<!-- /MAGI -->
