# 知能とは何か

<!-- MAGI -->
> この章の本文は AI（MAGI）が出典をもとに書いた初稿で、専門家の査読はまだ受けていません。誤りや古くなった記述は、出典を添えた Issue または Pull Request で指摘してください。

## この章で扱うこと

知能はどのように定義され、AI はどのような歴史をたどってきたのか。

「人工知能（artificial intelligence, AI）」という言葉は、70 年近く使われてきたにもかかわらず、厳密な定義について合意がない。
その原因の一つは、そもそも「知能」の定義に合意がないことにある。
本章ではまず、知能をめぐる代表的な定義の試みを紹介し、次に AI がどのように定義・分類されてきたかを整理する。
そのうえで、記号処理の時代から深層学習と大規模言語モデルの時代までの AI の歴史を概観し、最後に本書の各章がどのような関係にあるかを示す。

## 知能の定義をめぐって

### 多様な定義

心理学・哲学・計算機科学は、それぞれの関心から知能を定義してきた。
レッグとフッターは、知能について書かれた 70 余りの定義を集めて比較し、多くの定義に共通する要素として、(1) 個体が環境と相互作用する性質であること、(2) 何らかの目標を達成する能力であること、(3) 新しい状況に適応する能力であること、を挙げた[^legg2007]。
そのうえで彼らは、知能を「幅広い環境において目標を達成する、エージェントの能力」と要約している[^legg2007]。

この要約は、本書の多くの章で採用する見方と相性がよい。
第9章「[エージェントと強化学習](09-agents-and-rl.md)」で扱うように、AI の標準的な教科書も、AI を「環境の中で知覚し行動するエージェント」を設計する学問として整理している[^russell2020]。

### 技能と汎化

一方、ショレは、特定の課題での**技能**（skill）の高さと**知能**を区別すべきだと論じた[^chollet2019]。
大量のデータや事前の知識を与えれば、ある課題での技能はいくらでも高められる。
しかしそれは、新しい課題にどれだけ効率よく適応できるかという意味での知能を示すとは限らない。
ショレは知能を、未知の課題に対する技能の獲得の効率（少ない経験と事前知識から、どれだけ汎化できるか）として定義することを提案し、その評価のための課題集（ARC）を作成した[^chollet2019]。

この区別は、AI の進歩を評価するときに重要になる。
あるベンチマークで人間を上回ったことが、ただちに「人間並みの知能」を意味するわけではない（第12章「[評価・安全性・ガバナンス](12-evaluation-safety-governance.md)」参照）。

### 行動による定義：チューリング・テスト

知能を内面から定義することの難しさを避けるため、チューリングは 1950 年の論文で、「機械は考えることができるか」という問いを、行動によって判定できる問いに置き換えることを提案した[^turing1950]。
それが「模倣ゲーム」、後に**チューリング・テスト**と呼ばれるものである。
質問者が、文字のやりとりだけで相手が人間か機械かを区別できなければ、その機械は考えていると見なしてよい、という考え方である[^turing1950]。

チューリング・テストは、知能を外から観察できる振る舞いで捉えるという方向を示した。
同時に、振る舞いが知的に見えることと、本当に「理解」していることは同じなのかという問いを残した。
サールの「中国語の部屋」の思考実験は、記号を規則どおりに操作するだけのシステムは、外から見て正しく振る舞っても意味を理解しているとは言えない、と主張した[^searle1980]。
この論争は、大規模言語モデルの登場によって改めて注目されている（第8章「[言語](08-language.md)」、第11章「[認知科学との接点](11-cognitive-science.md)」参照）。

## AI の定義と分類

### 四つの見方

ラッセルとノーヴィグの教科書は、AI の定義を二つの軸で整理している[^russell2020]。
一つは、目標を**人間らしさ**に置くか、**合理性**（与えられた目標に照らして最善の行動をとること）に置くかという軸、もう一つは、**思考**を問題にするか**行動**を問題にするかという軸である。

| | 人間らしさ | 合理性 |
| --- | --- | --- |
| 思考 | 人間のように考える（認知のモデル化） | 合理的に考える（論理による推論） |
| 行動 | 人間のように振る舞う（チューリング・テスト） | 合理的に行動する（合理的エージェント） |

同書は、このうち「合理的に行動するエージェント」という見方を中心に据えている[^russell2020]。
本書も、知能を特定の実現方法ではなく、目標と環境に対する振る舞いで捉えるこの見方を基本とする。

### 弱い AI・強い AI、特化型・汎用

AI は、ほかにもいくつかの観点から分類される。

- **弱い AI と強い AI**: サールによる区別で、弱い AI は知能の研究の道具としての AI、強い AI は適切にプログラムされた計算機がそれ自体で心をもつという主張を指す[^searle1980]。
- **特化型 AI と汎用 AI**: 特定の課題に特化したシステムと、人間のように幅広い課題をこなせる汎用人工知能（AGI）の区別。AGI の定義と、それがいつ実現するかについては、研究者の間でも見解が大きく分かれている。
- **記号的 AI と統計的・接続主義的 AI**: 知識を記号と規則で明示的に表すか、データからの学習によって分散した表現として獲得するか、という手法の違い（第11章「記号主義と接続主義」参照）。

### 「AI」という言葉の揺れ

「AI」という言葉が指すものは、時代によって変わってきた。
かつて AI の研究課題だったもの（文字認識、経路探索、チェスなど）は、実用化されると「単なるアルゴリズム」と見なされ、AI と呼ばれなくなる傾向がある。
現在の一般的な用法では、AI は機械学習、とりわけ深層学習と生成 AI を指すことが多い。
本書では、記号処理から深層学習までを含む広い意味で AI という言葉を使う。

## AI の歴史（記号処理、冬の時代、統計的学習、深層学習）

### 前史

AI の源流は、計算と神経の研究の両方にある。
1943 年、マカロックとピッツは、神経細胞を、入力の重みつき和がしきい値を超えると発火する単純な論理素子として表し、そのネットワークで論理演算が表現できることを示した[^mcculloch1943]。
1948 年にはシャノンが情報理論を[^shannon1948]、1950 年にはチューリングが機械の知能についての論文を発表した[^turing1950]。

### 誕生と記号処理の時代（1950 年代〜1970 年代前半）

1955 年、マッカーシー、ミンスキー、ロチェスター、シャノンは、翌年の夏にダートマス大学で研究会を開くための提案書を書き、その中で「artificial intelligence」という言葉を用いた[^mccarthy1955]。
提案書は、「学習やその他の知能のあらゆる側面は、原理的には機械がそれを模擬できるほど正確に記述できる」という推測を出発点としていた[^mccarthy1955]。

初期の AI は、問題を記号で表し、その操作として推論や探索を行う**記号処理**が中心であった。
ニューウェルとサイモンは、知能は記号を操作するシステムによって実現されるとする「物理記号システム仮説」を唱え、探索による問題解決を知能の中心に据えた[^newell1976]。
定理の証明、パズル、チェスなどで成果が上がり、楽観的な予測も多く語られた。

同じ時期、ローゼンブラットは学習する神経回路のモデルとして**パーセプトロン**を提案した[^rosenblatt1958]。
しかしミンスキーとパパートは 1969 年の著書で、単純なパーセプトロンには表現できない関数（排他的論理和など）があることを示し、ニューラルネットワークの研究は停滞した[^minsky1969]。

### 最初の冬の時代

1970 年代に入ると、初期の楽観的な予測が実現しないことが明らかになった。
現実の問題では、探索すべき可能性の数が爆発的に増える（組み合わせ爆発）こと、常識的な知識を大量に必要とすることなどが壁となった。
英国では 1973 年のライトヒル報告が AI 研究の成果に厳しい評価を下し[^lighthill1973]、研究資金は大きく削減された。
この時期は、後に「AI の冬」と呼ばれる。

### エキスパートシステムと第二の冬（1980 年代〜1990 年代前半）

1980 年代には、専門家の知識を「もし〜ならば〜」という規則の形で大量に蓄え、推論させる**エキスパートシステム**が実用化され、AI は再び注目を集めた。
感染症の診断と治療を支援する MYCIN などがその例である[^shortliffe1976]。
日本では、1982 年から通商産業省の主導で、論理による推論を高速に行う計算機をめざす「第五世代コンピュータ」プロジェクトが進められた[^nilsson2010]。

しかし、専門家の知識を規則として書き出す作業（知識獲得）には大きな手間がかかり、規則の数が増えると保守が難しくなった。
想定外の状況にも弱かった。
エキスパートシステムの市場は 1980 年代末に縮小し、第二の冬が訪れた[^nilsson2010]。

### ニューラルネットワークの復活

その間にも、ニューラルネットワークの研究は続いていた。
1980 年、福島邦彦は、視覚野の構造に着想を得た多層の神経回路モデル**ネオコグニトロン**を発表し、これは後の畳み込みニューラルネットワークの原型となった[^fukushima1980]。
1982 年にはホップフィールドが、物理学の考え方を用いた連想記憶のネットワークを提案した[^hopfield1982]。
1986 年、ラメルハート、ヒントン、ウィリアムズは、多層のネットワークを学習させる**誤差逆伝播法**の有効性を示し[^rumelhart1986]、ニューラルネットワークの研究は再び活発になった（第5章参照）。

### 統計的学習の時代（1990 年代〜2000 年代）

1990 年代からは、データから統計的に規則を学ぶ**機械学習**が AI の中心になっていった。
サポートベクターマシン[^cortes1995]やランダムフォレスト[^breiman2001]などの手法が、理論的な裏づけと実用的な性能を兼ね備えて広く使われた（第4章参照）。
確率を用いて不確かさを扱う方法も発展し[^pearl1988]、インターネットの普及によって学習に使えるデータが急増した。

1997 年には、IBM のチェス専用計算機ディープ・ブルーが世界チャンピオンのカスパロフに勝利した[^campbell2002]。
これは、大規模な探索と専用のハードウェアによる成果であった。

### 深層学習の時代（2010 年代〜）

2006 年ごろから、ヒントンらは多層のネットワークを段階的に学習させる手法を示し[^hinton2006]、「深層学習」という言葉が広まり始めた。
転機となったのは、2012 年の画像認識の競技会（ILSVRC）である。
クリジェフスキー、サツケヴァー、ヒントンの畳み込みニューラルネットワーク（AlexNet）は、GPU による大規模な学習によって、それまでの手法を大きく上回る精度を示した[^krizhevsky2012]。
これ以降、深層学習は画像・音声・言語の多くの課題で従来の手法を置き換えていった[^lecun2015]。

2016 年には、深層学習と強化学習と探索を組み合わせた AlphaGo が、囲碁でトップ棋士に勝利した[^silver2016]。
2017 年には、注意機構だけで系列を処理する **Transformer** が提案され[^vaswani2017]、これを大規模なデータで事前学習した**大規模言語モデル**（LLM）が急速に発展した（第6章参照）。
2022 年末に公開された対話型の言語モデル ChatGPT は、短期間に非常に多くの利用者を獲得し、生成 AI を社会の広い範囲に知らしめた。

2024 年には、ニューラルネットワークの基礎を築いたホップフィールドとヒントンにノーベル物理学賞が、タンパク質の構造予測と設計に貢献したハサビス、ジャンパー、ベイカーにノーベル化学賞が授与され、AI の研究が科学全体に及ぼす影響の大きさを象徴する出来事となった。

### 歴史から読み取れること

AI の歴史は、期待の高まりと失望（冬の時代）を繰り返してきた。
また、主流となる方法も、記号処理、統計的学習、深層学習と移り変わってきた。
現在の深層学習と大規模言語モデルの成功も、この歴史の一部として、何ができて何ができないのかを冷静に見極める必要がある。

## 本書の地図

本書の各章は、次のような関係にある。

| 部分 | 章 | 内容 |
| --- | --- | --- |
| 導入と基礎 | 第1章「知能とは何か」、第2章「[基礎](02-foundations.md)」 | 知能と AI の定義と歴史、AI を学ぶための数学と計算機科学 |
| 方法 | 第3章「[探索と推論](03-search-and-reasoning.md)」、第4章「[機械学習](04-machine-learning.md)」、第5章「[深層学習](05-deep-learning.md)」、第6章「[生成AIと大規模言語モデル](06-generative-ai-and-llms.md)」 | 記号的な方法から統計的な学習、深層学習、生成 AI へ |
| 能力 | 第7章「[知覚](07-perception.md)」、第8章「[言語](08-language.md)」、第9章「[エージェントと強化学習](09-agents-and-rl.md)」、第10章「[ロボティクス](10-robotics.md)」 | 見る・聞く、話す・理解する、行動し学ぶ、身体をもって動く |
| 人間と社会 | 第11章「[認知科学との接点](11-cognitive-science.md)」、第12章「[評価・安全性・ガバナンス](12-evaluation-safety-governance.md)」、第13章「[応用](13-applications.md)」 | 人の知能との関係、リスクと制度、科学・医療・産業での利用 |

各章は独立して読めるように書かれているが、第2章の数学は第4章以降の多くの章の前提となる。
初めて AI を学ぶ読者は、第1章・第4章・第5章・第6章を先に読み、必要に応じて他の章を参照するとよい。

[^legg2007]: Shane Legg and Marcus Hutter, "Universal Intelligence: A Definition of Machine Intelligence," *Minds and Machines* 17, no. 4 (2007): 391–444, https://doi.org/10.1007/s11023-007-9079-x.

[^russell2020]: Stuart Russell and Peter Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed. (Hoboken, NJ: Pearson, 2020).

[^chollet2019]: François Chollet, "On the Measure of Intelligence," arXiv:1911.01547 (2019), https://arxiv.org/abs/1911.01547.

[^turing1950]: Alan M. Turing, "Computing Machinery and Intelligence," *Mind* 59, no. 236 (1950): 433–460, https://doi.org/10.1093/mind/LIX.236.433.

[^searle1980]: John R. Searle, "Minds, Brains, and Programs," *Behavioral and Brain Sciences* 3, no. 3 (1980): 417–424, https://doi.org/10.1017/S0140525X00005756.

[^mcculloch1943]: Warren S. McCulloch and Walter Pitts, "A Logical Calculus of the Ideas Immanent in Nervous Activity," *Bulletin of Mathematical Biophysics* 5 (1943): 115–133, https://doi.org/10.1007/BF02478259.

[^shannon1948]: Claude E. Shannon, "A Mathematical Theory of Communication," *Bell System Technical Journal* 27, no. 3 (1948): 379–423, https://doi.org/10.1002/j.1538-7305.1948.tb01338.x.

[^mccarthy1955]: John McCarthy et al., "A Proposal for the Dartmouth Summer Research Project on Artificial Intelligence, August 31, 1955," *AI Magazine* 27, no. 4 (2006): 12–14, https://doi.org/10.1609/aimag.v27i4.1904.

[^newell1976]: Allen Newell and Herbert A. Simon, "Computer Science as Empirical Inquiry: Symbols and Search," *Communications of the ACM* 19, no. 3 (1976): 113–126, https://doi.org/10.1145/360018.360022.

[^rosenblatt1958]: Frank Rosenblatt, "The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain," *Psychological Review* 65, no. 6 (1958): 386–408, https://doi.org/10.1037/h0042519.

[^minsky1969]: Marvin Minsky and Seymour Papert, *Perceptrons: An Introduction to Computational Geometry* (Cambridge, MA: MIT Press, 1969).

[^lighthill1973]: James Lighthill, "Artificial Intelligence: A General Survey," in *Artificial Intelligence: A Paper Symposium* (London: Science Research Council, 1973).

[^shortliffe1976]: Edward H. Shortliffe, *Computer-Based Medical Consultations: MYCIN* (New York: Elsevier, 1976).

[^nilsson2010]: Nils J. Nilsson, *The Quest for Artificial Intelligence: A History of Ideas and Achievements* (Cambridge: Cambridge University Press, 2010).

[^fukushima1980]: Kunihiko Fukushima, "Neocognitron: A Self-Organizing Neural Network Model for a Mechanism of Pattern Recognition Unaffected by Shift in Position," *Biological Cybernetics* 36 (1980): 193–202, https://doi.org/10.1007/BF00344251.

[^hopfield1982]: John J. Hopfield, "Neural Networks and Physical Systems with Emergent Collective Computational Abilities," *Proceedings of the National Academy of Sciences* 79, no. 8 (1982): 2554–2558, https://doi.org/10.1073/pnas.79.8.2554.

[^rumelhart1986]: David E. Rumelhart, Geoffrey E. Hinton, and Ronald J. Williams, "Learning Representations by Back-Propagating Errors," *Nature* 323 (1986): 533–536, https://doi.org/10.1038/323533a0.

[^cortes1995]: Corinna Cortes and Vladimir Vapnik, "Support-Vector Networks," *Machine Learning* 20 (1995): 273–297, https://doi.org/10.1007/BF00994018.

[^breiman2001]: Leo Breiman, "Random Forests," *Machine Learning* 45 (2001): 5–32, https://doi.org/10.1023/A:1010933404324.

[^pearl1988]: Judea Pearl, *Probabilistic Reasoning in Intelligent Systems: Networks of Plausible Inference* (San Mateo, CA: Morgan Kaufmann, 1988).

[^campbell2002]: Murray Campbell, A. Joseph Hoane Jr., and Feng-hsiung Hsu, "Deep Blue," *Artificial Intelligence* 134, no. 1–2 (2002): 57–83, https://doi.org/10.1016/S0004-3702(01)00129-1.

[^hinton2006]: Geoffrey E. Hinton, Simon Osindero, and Yee-Whye Teh, "A Fast Learning Algorithm for Deep Belief Nets," *Neural Computation* 18, no. 7 (2006): 1527–1554, https://doi.org/10.1162/neco.2006.18.7.1527.

[^krizhevsky2012]: Alex Krizhevsky, Ilya Sutskever, and Geoffrey E. Hinton, "ImageNet Classification with Deep Convolutional Neural Networks," in *Advances in Neural Information Processing Systems 25* (2012): 1097–1105.

[^lecun2015]: Yann LeCun, Yoshua Bengio, and Geoffrey Hinton, "Deep Learning," *Nature* 521 (2015): 436–444, https://doi.org/10.1038/nature14539.

[^silver2016]: David Silver et al., "Mastering the Game of Go with Deep Neural Networks and Tree Search," *Nature* 529 (2016): 484–489, https://doi.org/10.1038/nature16961.

[^vaswani2017]: Ashish Vaswani et al., "Attention Is All You Need," in *Advances in Neural Information Processing Systems 30* (2017), arXiv:1706.03762, https://arxiv.org/abs/1706.03762.
<!-- /MAGI -->
