# 認知科学との接点

<!-- MAGI -->
> この章の本文は AI（MAGI）が出典をもとに書いた初稿で、専門家の査読はまだ受けていません。誤りや古くなった記述は、出典を添えた Issue または Pull Request で指摘してください。
> 本章の後半は、研究者の間でも見解が大きく分かれる問題を扱います。確立した知見と、議論の分かれる見解を区別して読んでください。

## この章で扱うこと

人の知能の研究と AI は、互いに何を学び合ってきたのか。

AI と**認知科学**（心と知能の働きを、心理学・神経科学・言語学・哲学・計算機科学などを横断して研究する分野）は、同じ時代に、互いに影響し合いながら生まれた。
AI は人の知能を手本にし、認知科学は AI の計算モデルを人の心を理解するための道具として使ってきた。
深層学習の時代になっても、ニューラルネットワークと脳の比較、言語モデルと人の言語能力の比較など、両者の対話は続いている[^hassabis2017]。

本章では、まず人の認知を計算として捉えるモデルの考え方を紹介し、次に神経科学とニューラルネットワークの関係をたどる。
続いて、AI と認知科学を長く二分してきた記号主義と接続主義の論争、人の子どもの発達と学習から AI が学べることを扱う。
最後に、機械は理解しているのか、意識をもちうるのかという問いをめぐる議論を整理する。

## 人の認知のモデル

### 情報処理としての心

20 世紀半ば、心を外から観察できる行動だけで説明しようとした行動主義に対して、心を情報を処理するシステムとして捉え、その内部の過程をモデル化しようとする**認知革命**が起きた。
計算機の登場は、記号を操作して問題を解く機械が実際に作れることを示し、心の働きを計算として研究する道を開いた。
ニューウェルとサイモンは、人が問題を解くときの思考の過程を記録し、それを計算機のプログラムとして再現することで、探索による問題解決のモデルを作った[^newell1976]（第3章参照）。

### 説明の三つの水準

マーは、視覚の研究を通じて、情報処理のシステムを理解するには、三つの水準を区別する必要があると論じた[^marr1982]（第7章参照）。

| 水準 | 問い |
| --- | --- |
| 計算理論 | 何を、なぜ計算するのか（目的と制約） |
| 表現とアルゴリズム | どのような表現を使い、どのような手順で計算するのか |
| 実装 | その計算を、物理的に（脳や計算機で）どう実現するのか |

この区別は、AI と脳を比べるときにも役立つ。
たとえば、AI と脳が同じ計算理論の問題を解いていても、アルゴリズムや実装はまったく異なりうる。

### 統一的な認知アーキテクチャ

ニューウェルは、記憶・学習・問題解決・言語などを個別に説明するのではなく、一つのシステムとして統一的に説明する**認知アーキテクチャ**の構築を呼びかけた[^newell1990]。
その流れから生まれた Soar や ACT-R などのアーキテクチャは、人の反応時間や誤りのパターンを再現するモデルとして、認知心理学の研究に使われてきた。

### 二つの思考のモード

人の判断は、必ずしも論理的・合理的ではない。
トヴェルスキーとカーネマンは、人が不確かな状況で判断するとき、少数の経験則（ヒューリスティクス）に頼り、その結果として系統的な偏り（バイアス）が生じることを示した[^tversky1974]。
カーネマンは、速く直感的で自動的な思考（システム 1）と、遅く熟慮的で努力を要する思考（システム 2）を区別する見方を広めた[^kahneman2011]。
大規模言語モデルが即座に答えを出す振る舞いと、思考の連鎖（第6章参照）によって段階的に推論する振る舞いを、この二つのモードにたとえる議論もある。

## 神経科学とニューラルネットワーク

### 脳から着想を得た計算

ニューラルネットワークは、その名のとおり、脳の神経細胞のネットワークから着想を得たものである。
マカロックとピッツの人工ニューロン[^mcculloch1943]、ローゼンブラットのパーセプトロン[^rosenblatt1958]（第1章参照）は、脳の働きを計算として理解しようとする試みでもあった。
畳み込みニューラルネットワークは、ヒューベルとウィーゼルによる視覚野の研究[^hubel1962] と、それにもとづく福島のネオコグニトロン[^fukushima1980] に由来する（第5章参照）。

### 強化学習とドーパミン

神経科学と AI の対話が最も実りをもたらした例の一つが、強化学習である。
シュルツ、ダヤン、モンタギューは、サルの中脳のドーパミン神経細胞が、報酬そのものではなく、予想していた報酬と実際の報酬の差（報酬予測誤差）に応じて活動することを示し、それが強化学習の TD 誤差（第9章参照）とよく一致することを指摘した[^schultz1997]。
これは、AI のために作られた計算理論が、脳の学習の仕組みを説明する手がかりになった例である。

### 深層学習と脳の比較

近年では、深層ニューラルネットワークを、脳の情報処理のモデルとして使う研究が進んでいる。
ヤミンズとディカルロは、物体認識の課題で高い性能をもつように学習させた CNN の内部の表現が、サルの視覚野の神経活動をよく予測することを示し、課題の性能を最適化したモデルが脳のモデルにもなりうることを論じた[^yamins2016]。
同様に、言語モデルの内部の表現が、文章を読んでいる人の脳活動を予測するという研究もある。

### 違いも大きい

一方で、現在のニューラルネットワークと脳の違いも大きい。

- 脳は誤差逆伝播法をそのまま実行しているとは考えにくく、脳がどのように学習しているかは未解決の問題である。
- 脳は、人工のニューラルネットワークよりはるかに少ないエネルギーで動き、はるかに少ないデータから学ぶ。
- 脳の神経細胞は、電気的なスパイクで情報を伝え、多様な種類の細胞と化学物質が関わる、はるかに複雑な系である。

ハサビスらは、神経科学と AI がこれからも互いに着想を与え合うべきだと論じ、注意、記憶、継続学習、想像と計画などを、脳から学べる領域として挙げている[^hassabis2017]。

## 記号主義と接続主義

### 二つの立場

AI と認知科学は、知能の基本的な仕組みについて、二つの立場に長く分かれてきた。

| | 記号主義 | 接続主義 |
| --- | --- | --- |
| 知能の基盤 | 記号とその規則による操作 | 多数の単純な素子の結びつきの強さ |
| 知識の表し方 | 明示的な規則や論理式 | ネットワーク全体に分散した表現 |
| 学習 | 規則の獲得・追加 | 結びつきの重みの調整 |
| 代表 | 物理記号システム仮説[^newell1976]、エキスパートシステム | 並列分散処理（PDP）[^rumelhart1986pdp]、深層学習 |
| 得意なこと | 論理的推論、組み合わせ、説明 | パターン認識、雑音への強さ、学習 |

1980 年代、ラメルハートとマクレランドらの**並列分散処理**（PDP）の研究は、規則を明示的にもたないネットワークが、言語や認知の振る舞いを再現できることを示し、接続主義の考え方を広めた[^rumelhart1986pdp]。

### 体系性をめぐる論争

これに対して、フォーダーとピリシンは、人の思考には**体系性**があると論じた[^fodor1988]。
「ジョンがメアリーを愛している」と考えられる人は、必ず「メアリーがジョンを愛している」とも考えられる。
彼らは、このような構造的な性質は、記号と、その組み合わせの規則によってこそ説明でき、接続主義のネットワークは、記号的なシステムを実装する手段にすぎないか、さもなければ思考を説明できないと主張した[^fodor1988]。

### 現在の状況

深層学習の大きな成功は、接続主義の側に大きく軍配を上げたように見える。
大規模言語モデルは、明示的な文法規則をもたずに、文法的に正しく、構造的にも複雑な文章を生成する。
一方で、新しい組み合わせへの汎化（体系的な汎化）や、厳密な論理的推論、少ない例からの学習において、現在のモデルには依然として弱点があるとする研究も多い[^lake2017]。
そこで、ニューラルネットワークの学習能力と、記号的な推論の厳密さを組み合わせる**ニューロシンボリック**な方法も研究されている。
二つの立場の対立は、どちらか一方の勝利ではなく、どのように統合するかという問いへと移りつつある。

## 発達と学習

### 子どもはどのように学ぶか

チューリングは 1950 年の論文で、大人の心を模倣するプログラムを作る代わりに、子どもの心を模倣するプログラムを作り、それを教育する方が容易かもしれないと述べた[^turing1950]。
人の子どもは、驚くほど少ない経験から、言葉、物の性質、他者の心について学ぶ。
現在の AI が膨大なデータを必要とすることとは対照的である。

### 人のように学び考える機械

レイク、ウルマン、テネンバウム、ガーシュマンは、人のように学び考える機械を作るには、パターン認識の能力だけでは足りないと論じた[^lake2017]。
彼らは、人の学習を支える要素として、次のようなものを挙げている[^lake2017]。

- **直観的な物理学と心理学**: 乳児のころから、物は支えがなければ落ちる、人は目的をもって行動する、といった基本的な理解をもつ。
- **因果的なモデルの構築**: 世界がどう動くかについてのモデルを作り、それを使って説明し予測する。
- **合成性**: 既知の要素を組み合わせて、新しい概念を作る。
- **学習することの学習**: 過去の学習の経験を、新しい課題を速く学ぶために生かす。

### 言語の獲得

子どもが言語を獲得する過程も、AI と認知科学の対話の重要な主題である。
子どもは、限られた量の言語の入力から、その言語の文法を身につける。
チョムスキーは、これを説明するために、人には言語の獲得を可能にする生得的な仕組みがあると論じた[^chomsky1957]。
大規模言語モデルは、子どもが一生で接するよりもはるかに多くの文章から学ぶため、その成功がただちに生得性の議論に決着をつけるわけではない。
少ないデータから効率よく学ぶ仕組みの解明は、AI と認知科学に共通する課題である。

### 言語モデルを認知心理学で調べる

一方、大規模言語モデルそのものを、認知心理学の実験の手法で調べる研究も始まっている。
ビンツとシュルツは、認知心理学の古典的な課題を言語モデルに解かせ、ある課題では人と似た振る舞いや偏りを示し、別の課題では人と大きく異なることを報告した[^binz2023]。
他者の信念を推測する「心の理論」の課題についても、言語モデルが解けるという報告と、課題の表現を少し変えるだけで失敗するという報告があり、評価は分かれている[^ullman2023]。

## 理解と意識をめぐる議論

### 理解

機械は言語や世界を「理解」しているのか。
サールの「中国語の部屋」[^searle1980] は、記号を規則どおりに操作するだけでは理解には至らないと主張し、ハーナッドの**記号接地問題**は、記号の意味が世界とのつながりなしには決まらないことを指摘した[^harnad1990]（第8章参照）。
大規模言語モデルの登場によって、これらの議論は抽象的な思考実験から、実在するシステムについての問いへと変わった[^mitchell2023]。

理解についての見解は、大きく次のように分かれている。

- 言語モデルは文章の統計的なパターンを学んでいるだけで、意味を理解していない。
- 言語モデルの内部には世界の構造を反映した表現があり、ある種の理解をもつ。
- 「理解」には程度や種類があり、人とは異なる種類の理解として捉えるべきである。

### 意識

さらに難しいのが、機械は**意識**（主観的な経験）をもちうるのかという問いである。
意識が何であり、どのような条件で生じるのかについては、神経科学と哲学の中でも合意がない。
意識についての科学的な理論（情報の広域的な共有を重視する理論、情報の統合の度合いを重視する理論など）のどれを採るかによって、AI が意識をもちうるかの答えも変わる。

現在の多くの研究者は、現在の AI のシステムが意識をもつという強い根拠はないと考えている。
一方で、AI が人間らしく振る舞うほど、人はそこに心や感情を見出しやすくなる。
ワイゼンバウムが ELIZA で気づいたように（第8章参照）、人が機械に心を読み込む傾向そのものが、社会的な問題となりうる。

### 拡張された心

心はどこにあるのかという問いも、AI によって新しい意味をもつ。
クラークとチャーマーズは、ノートや道具のように、人が認知の過程で常に頼る外部の資源は、心の一部とみなせるという**拡張された心**の考え方を示した[^clark1998]。
人が AI を、記憶し、調べ、考えるための道具として日常的に使うようになったとき、人の知能と AI の境界はどこにあるのか。
これは、第13章で扱う教育や労働への影響とも関わる問いである。

[^hassabis2017]: Demis Hassabis et al., "Neuroscience-Inspired Artificial Intelligence," *Neuron* 95, no. 2 (2017): 245–258, https://doi.org/10.1016/j.neuron.2017.06.011.

[^newell1976]: Allen Newell and Herbert A. Simon, "Computer Science as Empirical Inquiry: Symbols and Search," *Communications of the ACM* 19, no. 3 (1976): 113–126, https://doi.org/10.1145/360018.360022.

[^marr1982]: David Marr, *Vision: A Computational Investigation into the Human Representation and Processing of Visual Information* (San Francisco: W. H. Freeman, 1982).

[^newell1990]: Allen Newell, *Unified Theories of Cognition* (Cambridge, MA: Harvard University Press, 1990).

[^tversky1974]: Amos Tversky and Daniel Kahneman, "Judgment under Uncertainty: Heuristics and Biases," *Science* 185, no. 4157 (1974): 1124–1131, https://doi.org/10.1126/science.185.4157.1124.

[^kahneman2011]: Daniel Kahneman, *Thinking, Fast and Slow* (New York: Farrar, Straus and Giroux, 2011).

[^mcculloch1943]: Warren S. McCulloch and Walter Pitts, "A Logical Calculus of the Ideas Immanent in Nervous Activity," *Bulletin of Mathematical Biophysics* 5 (1943): 115–133, https://doi.org/10.1007/BF02478259.

[^rosenblatt1958]: Frank Rosenblatt, "The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain," *Psychological Review* 65, no. 6 (1958): 386–408, https://doi.org/10.1037/h0042519.

[^hubel1962]: David H. Hubel and Torsten N. Wiesel, "Receptive Fields, Binocular Interaction and Functional Architecture in the Cat's Visual Cortex," *Journal of Physiology* 160, no. 1 (1962): 106–154, https://doi.org/10.1113/jphysiol.1962.sp006837.

[^fukushima1980]: Kunihiko Fukushima, "Neocognitron: A Self-Organizing Neural Network Model for a Mechanism of Pattern Recognition Unaffected by Shift in Position," *Biological Cybernetics* 36 (1980): 193–202, https://doi.org/10.1007/BF00344251.

[^schultz1997]: Wolfram Schultz, Peter Dayan, and P. Read Montague, "A Neural Substrate of Prediction and Reward," *Science* 275, no. 5306 (1997): 1593–1599, https://doi.org/10.1126/science.275.5306.1593.

[^yamins2016]: Daniel L. K. Yamins and James J. DiCarlo, "Using Goal-Driven Deep Learning Models to Understand Sensory Cortex," *Nature Neuroscience* 19 (2016): 356–365, https://doi.org/10.1038/nn.4244.

[^rumelhart1986pdp]: David E. Rumelhart, James L. McClelland, and the PDP Research Group, *Parallel Distributed Processing: Explorations in the Microstructure of Cognition*, 2 vols. (Cambridge, MA: MIT Press, 1986).

[^fodor1988]: Jerry A. Fodor and Zenon W. Pylyshyn, "Connectionism and Cognitive Architecture: A Critical Analysis," *Cognition* 28, no. 1–2 (1988): 3–71, https://doi.org/10.1016/0010-0277(88)90031-5.

[^lake2017]: Brenden M. Lake et al., "Building Machines That Learn and Think like People," *Behavioral and Brain Sciences* 40 (2017): e253, https://doi.org/10.1017/S0140525X16001837.

[^turing1950]: Alan M. Turing, "Computing Machinery and Intelligence," *Mind* 59, no. 236 (1950): 433–460, https://doi.org/10.1093/mind/LIX.236.433.

[^chomsky1957]: Noam Chomsky, *Syntactic Structures* (The Hague: Mouton, 1957).

[^binz2023]: Marcel Binz and Eric Schulz, "Using Cognitive Psychology to Understand GPT-3," *Proceedings of the National Academy of Sciences* 120, no. 6 (2023): e2218523120, https://doi.org/10.1073/pnas.2218523120.

[^ullman2023]: Tomer Ullman, "Large Language Models Fail on Trivial Alterations to Theory-of-Mind Tasks," arXiv:2302.08399 (2023), https://arxiv.org/abs/2302.08399.

[^searle1980]: John R. Searle, "Minds, Brains, and Programs," *Behavioral and Brain Sciences* 3, no. 3 (1980): 417–424, https://doi.org/10.1017/S0140525X00005756.

[^harnad1990]: Stevan Harnad, "The Symbol Grounding Problem," *Physica D* 42, no. 1–3 (1990): 335–346, https://doi.org/10.1016/0167-2789(90)90087-6.

[^mitchell2023]: Melanie Mitchell and David C. Krakauer, "The Debate over Understanding in AI's Large Language Models," *Proceedings of the National Academy of Sciences* 120, no. 13 (2023): e2215907120, https://doi.org/10.1073/pnas.2215907120.

[^clark1998]: Andy Clark and David Chalmers, "The Extended Mind," *Analysis* 58, no. 1 (1998): 7–19, https://doi.org/10.1093/analys/58.1.7.
<!-- /MAGI -->
