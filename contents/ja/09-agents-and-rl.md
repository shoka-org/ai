# エージェントと強化学習

<!-- MAGI -->
> この章の本文は AI（MAGI）が出典をもとに書いた初稿で、専門家の査読はまだ受けていません。誤りや古くなった記述は、出典を添えた Issue または Pull Request で指摘してください。

## この章で扱うこと

環境の中で行動し、試行錯誤から学ぶ主体をどう作るのか。

第4章で扱った教師あり学習では、正解が与えられていた。
しかし、自転車の乗り方やゲームの戦い方のように、各時点での「正解の行動」を誰も教えてくれないが、結果のよしあしは分かる、という問題も多い。
**強化学習**（reinforcement learning）は、行動の結果として得られる**報酬**をもとに、試行錯誤によって、よい行動のとり方を学ぶ枠組みである。

本章では、まず環境の中で行動する主体を表す**エージェント**の枠組みを示し、強化学習の数学的な基礎であるマルコフ決定過程を説明する。
次に、強化学習の主な方法である価値に基づく方法、方策勾配法、モデルベース強化学習を扱い、複数のエージェントが相互作用するマルチエージェントの問題に触れる。
最後に、大規模言語モデルを中心に据えた LLM エージェントを取り上げる。
強化学習の標準的な教科書として、サットンとバートのものがある[^sutton2018]。

## エージェントの枠組み

### エージェントとは

**エージェント**とは、センサーによって環境を**知覚**し、アクチュエータによって環境に**行動**する主体である[^russell2020]。
人間、動物、ロボット、ソフトウェアのプログラムなど、さまざまなものをエージェントとみなせる。
ラッセルとノーヴィグの教科書は、AI を、与えられた目標に照らして最善の行動を選ぶ**合理的エージェント**を設計する学問として整理している（第1章参照）[^russell2020]。

ウールドリッジとジェニングスは、エージェントの性質として、人間の直接の介入なしに動く**自律性**、他のエージェントとやりとりする**社会性**、環境の変化に応じる**反応性**、自ら目標に向けて行動を起こす**能動性**を挙げた[^wooldridge1995]。

### 環境の性質

エージェントの設計の難しさは、環境の性質によって大きく変わる[^russell2020]。

| 性質 | 易しい場合 | 難しい場合 |
| --- | --- | --- |
| 観測 | 完全に観測できる（チェス） | 一部しか観測できない（ポーカー、自動運転） |
| 決定性 | 行動の結果が確定している | 結果が確率的に決まる |
| エージェントの数 | 単独 | 複数（協調・競争） |
| 時間 | 離散的な手番 | 連続的に変化する |
| 既知性 | 環境の規則が分かっている | 規則を学ぶ必要がある |

### 強化学習の構成

強化学習では、エージェントと環境が次のようにやりとりする[^sutton2018]。

1. エージェントは、環境の**状態**を観測する。
2. エージェントは、**方策**（状態から行動を選ぶ規則）に従って**行動**を選ぶ。
3. 環境は、行動に応じて次の状態に移り、エージェントに**報酬**（数値）を与える。
4. これを繰り返す。

エージェントの目標は、その場の報酬ではなく、将来にわたって得られる報酬の合計（**収益**）を最大にすることである。
将来の報酬は、**割引率**によって少しずつ割り引いて合計するのが一般的である。

### 探索と活用のジレンマ

強化学習に特有の難しさが、**探索と活用のジレンマ**である[^sutton2018]。
これまでの経験で最もよいと分かっている行動をとる（活用）か、もっとよい行動があるかもしれないので新しい行動を試す（探索）か、を選ばなければならない。
活用ばかりでは、よりよい行動を見逃す。
探索ばかりでは、せっかく得た知識を生かせない。
この問題の最も単純な形が、複数のスロットマシンからどれを引くかを選ぶ**多腕バンディット問題**であり、第3章のモンテカルロ木探索の UCT もこの考え方を使っている。

## マルコフ決定過程

### 定式化

強化学習の問題は、多くの場合**マルコフ決定過程**（Markov decision process, MDP）として定式化される[^sutton2018]。
MDP は、次の要素からなる。

- 状態の集合
- 行動の集合
- 遷移確率：ある状態である行動をとったとき、次にどの状態に移るかの確率
- 報酬関数：状態と行動に対して得られる報酬
- 割引率

「マルコフ」とは、次の状態と報酬が、現在の状態と行動だけで決まり、それ以前の履歴によらないという性質を指す。

### 価値関数とベルマン方程式

ある状態から、ある方策に従って行動したときに期待される収益を、その状態の**価値**と呼ぶ。
状態だけでなく「状態と行動の組」の価値を考えたものを**行動価値**（Q 値）と呼ぶ。

ベルマンは、ある状態の価値が、すぐに得られる報酬と、次の状態の価値（を割り引いたもの）の和で表せるという関係を示した[^bellman1957]。
この**ベルマン方程式**は、大きな問題を、一歩先の小さな問題の繰り返しに分解する**動的計画法**の考え方にもとづいており、強化学習のほとんどのアルゴリズムの基礎となっている。

### 計画と学習

環境の遷移確率と報酬関数がすべて分かっていれば、ベルマン方程式を繰り返し解く（価値反復や方策反復）ことで最適な方策を計算できる。
これは第3章の「計画」にあたる。
強化学習が扱うのは、環境の仕組みが分かっておらず、実際に行動してみた経験から学ぶしかない場合である。

## 価値に基づく方法

### 時間差学習

**時間差学習**（temporal-difference learning, TD 学習）は、ある時点での価値の予測と、一歩進んだ後の「報酬＋次の状態の価値の予測」との差（TD 誤差）を使って、予測を少しずつ修正していく方法である[^sutton2018]。
最終的な結果を待たずに、予測どうしの食い違いから学べるのが特徴である。
TD 学習で学習したニューラルネットワークを使ったテザウロの TD-Gammon は、自己対局によってバックギャモンで人間のトップクラスに近い強さに達し、強化学習の可能性を早くから示した[^tesauro1995]。

TD 誤差に似た信号が、脳のドーパミン神経細胞の活動に見られることも知られている（第11章参照）。

### Q 学習

ワトキンスの **Q 学習**は、行動価値（Q 値）を TD 学習で直接学ぶ方法である[^watkins1992]。
実際にとった行動とは別に、「次の状態で最もよい行動をとった場合」の価値を使って更新するため、探索のためにランダムな行動をとりながらでも、最適な方策の価値を学べる。

### 深層 Q ネットワーク

状態の数が膨大な問題では、すべての状態と行動の組の Q 値を表に記録することはできない。
ムニらの**深層 Q ネットワーク**（DQN）は、Q 値を深層ニューラルネットワークで近似し、画面の画素だけを入力として、多数のアタリのビデオゲームを学習できることを示した[^mnih2015]。
学習を安定させるために、過去の経験を記録して無作為に取り出して学習に使う（経験再生）などの工夫が導入された[^mnih2015]。
これは、深層学習と強化学習を組み合わせた**深層強化学習**の出発点となった。

## 方策勾配法

### 方策を直接学ぶ

価値に基づく方法は、価値を学び、そこから最もよい行動を選ぶ。
これに対して**方策勾配法**は、方策そのものをパラメータで表し、収益の期待値が大きくなる方向に、そのパラメータを勾配法で直接更新する。
行動が連続的な値をとる問題（ロボットの関節の角度など）や、確率的な方策が望ましい問題に向いている。

ウィリアムズの REINFORCE アルゴリズムは、よい結果をもたらした行動の確率を上げ、悪い結果をもたらした行動の確率を下げるという、方策勾配法の基本的な形を示した[^williams1992]。

### アクター・クリティック

方策勾配法は、収益のばらつきが大きいために学習が不安定になりやすい。
そこで、方策（アクター）と、価値の推定（クリティック）を同時に学習し、クリティックの評価を使ってアクターを更新する**アクター・クリティック**法が使われる[^sutton2018]。

### PPO

シュルマンらの **PPO**（proximal policy optimization）は、一回の更新で方策が大きく変わりすぎないよう制限を加えることで、学習を安定させた方法である[^schulman2017]。
実装が簡単で性能も安定しているため、広く使われており、大規模言語モデルを人間のフィードバックで学習させる RLHF（第6章参照）でも用いられてきた[^ouyang2022]。

## モデルベース強化学習

### 環境のモデルを学ぶ

これまでの方法の多くは、環境の仕組みのモデルをもたず、経験から直接価値や方策を学ぶ（**モデルフリー**）。
これに対して**モデルベース強化学習**は、環境がどう変化するか（遷移と報酬）のモデルを経験から学び、そのモデルの中で先を予測したり計画したりする。

サットンの Dyna は、実際の経験から環境のモデルを学ぶと同時に、そのモデルから作った仮想的な経験でも学習することで、少ない経験で効率よく学べることを示した[^sutton1991]。
ハとシュミットフーバーは、環境の観測を圧縮して表現し、その未来を予測する「世界モデル」を学習し、その中で方策を学ぶ方法を示した[^ha2018]。

### モデルと探索の組み合わせ

AlphaGo と AlphaZero は、ゲームの規則（完全な環境のモデル）を使い、学習した価値と方策でモンテカルロ木探索を導いた（第3章参照）[^silver2016][^silver2018]。
その後継の MuZero は、ゲームの規則を与えられずに、計画に必要な部分だけを予測するモデルを自ら学習し、囲碁・チェス・将棋・アタリのゲームで高い性能を示した[^schrittwieser2020]。

### 利点と課題

モデルベースの方法は、実際の経験が高価な場合（ロボットや医療など）に、少ない試行で学べる可能性がある。
一方で、学習したモデルが不正確だと、その誤りが計画に持ち込まれるという問題がある。

## マルチエージェント

### 複数のエージェントの相互作用

現実の多くの場面では、複数のエージェントが同時に行動し、互いに影響を与え合う。
自動運転車どうし、市場の取引、チームでのスポーツ、交渉などである。
このとき、あるエージェントにとっての最善の行動は、他のエージェントの行動に依存する。
複数のエージェントの問題は、ゲーム理論の枠組みで分析される[^shoham2009]。

- **協調**: エージェントが共通の目標をもつ（例：倉庫の複数のロボット）
- **競争**: 一方の利益が他方の損失になる（例：チェス、囲碁）
- **混合**: 協調と競争が混在する（例：交渉、交通）

リットマンは、強化学習を二人のゼロ和ゲームに拡張したマルコフゲームの枠組みを示した[^littman1994]。

### 難しさ

マルチエージェントの強化学習には、固有の難しさがある。
他のエージェントも学習して方策を変えるため、各エージェントから見た環境が絶えず変化する（非定常性）。
また、チーム全体の成果に、どのエージェントの行動がどれだけ貢献したかを判定するのが難しい。

### 成果

それでも、複雑なゲームでの成果が報告されている。
ヴィニャルスらの AlphaStar は、多数のユニットを同時に操作し、相手の情報が一部しか見えないリアルタイム戦略ゲーム（スタークラフト II）で、人間の上位のプレイヤーの水準に達した[^vinyals2019]。
ブラウンとサンドホルムの Pluribus は、相手の手札が見えない多人数のポーカーで、人間のトッププレイヤーに勝ち越した[^brown2019]。

## LLM エージェント

### 言語モデルを中心にしたエージェント

大規模言語モデル（第6章参照）の登場によって、新しい種類のエージェントが生まれた。
**LLM エージェント**は、言語モデルを「頭脳」として、目標を理解し、計画を立て、外部のツールを使い、その結果を見て次の行動を決めることを繰り返す[^wang2024]。
強化学習のエージェントが報酬から行動を学ぶのに対し、LLM エージェントは、事前学習で獲得した広い知識と、自然言語による指示をもとに行動を選ぶ。

### 構成要素

LLM エージェントは、多くの場合、次の要素からなる[^wang2024]。

| 要素 | 役割 |
| --- | --- |
| 言語モデル | 状況を理解し、次に何をするかを決める |
| 計画 | 大きな目標を小さな手順に分解し、必要に応じて修正する |
| ツール | 検索、計算、プログラムの実行、ファイルの操作、ウェブの閲覧など |
| 記憶 | 会話や作業の履歴、外部のデータベースに保存した知識 |
| 環境からの観測 | ツールの実行結果、エラー、画面の状態など |

ヤオらの ReAct は、言語モデルに「考える（推論）」と「行動する（ツールの呼び出し）」を交互に生成させ、行動の結果を観測として次の推論に使う枠組みで、質問応答や意思決定の課題で性能を高めた[^yao2023]。
シックらの Toolformer は、言語モデルがどのツールをいつ使うかを自ら学べることを示した[^schick2023]。
パークらは、記憶・内省・計画を備えた多数の LLM エージェントを仮想の町に住まわせ、人間らしい社会的な振る舞いが現れることを示した[^park2023]。

### 応用

LLM エージェントは、プログラムの作成と修正、ウェブ上での調べもの、データの分析、研究の補助（本書の姉妹書『科学』第9章参照）など、多段階の作業を自動化する道具として使われ始めている。
現実のソフトウェアの不具合を修正できるかを測るベンチマークなど、エージェントとしての能力を評価する試みも進んでいる[^jimenez2024]。

### 課題

LLM エージェントには、次のような課題がある。

- **誤りの累積**: 多段階の作業では、途中の小さな誤りが積み重なり、最終的な結果を大きく損なうことがある。
- **幻覚**: 存在しないツールの機能や事実を前提に行動することがある（第6章参照）。
- **安全性**: 外部の文書やウェブページに埋め込まれた指示によって、エージェントが本来の目的と異なる行動をとらされること（プロンプト・インジェクション）や、権限をもつエージェントが意図しない操作を行うことが懸念されている（第12章参照）。
- **責任**: エージェントが自律的に行った行動の結果について、誰が責任を負うのかという問題がある。

エージェントにどこまでの権限を与え、どの段階で人間が確認するかを設計することは、技術的な課題であると同時に、社会的な課題でもある。

[^sutton2018]: Richard S. Sutton and Andrew G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed. (Cambridge, MA: MIT Press, 2018).

[^russell2020]: Stuart Russell and Peter Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed. (Hoboken, NJ: Pearson, 2020).

[^wooldridge1995]: Michael Wooldridge and Nicholas R. Jennings, "Intelligent Agents: Theory and Practice," *Knowledge Engineering Review* 10, no. 2 (1995): 115–152, https://doi.org/10.1017/S0269888900008122.

[^bellman1957]: Richard Bellman, *Dynamic Programming* (Princeton, NJ: Princeton University Press, 1957).

[^tesauro1995]: Gerald Tesauro, "Temporal Difference Learning and TD-Gammon," *Communications of the ACM* 38, no. 3 (1995): 58–68, https://doi.org/10.1145/203330.203343.

[^watkins1992]: Christopher J. C. H. Watkins and Peter Dayan, "Q-Learning," *Machine Learning* 8 (1992): 279–292, https://doi.org/10.1007/BF00992698.

[^mnih2015]: Volodymyr Mnih et al., "Human-Level Control through Deep Reinforcement Learning," *Nature* 518 (2015): 529–533, https://doi.org/10.1038/nature14236.

[^williams1992]: Ronald J. Williams, "Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning," *Machine Learning* 8 (1992): 229–256, https://doi.org/10.1007/BF00992696.

[^schulman2017]: John Schulman et al., "Proximal Policy Optimization Algorithms," arXiv:1707.06347 (2017), https://arxiv.org/abs/1707.06347.

[^ouyang2022]: Long Ouyang et al., "Training Language Models to Follow Instructions with Human Feedback," in *Advances in Neural Information Processing Systems 35* (2022), arXiv:2203.02155, https://arxiv.org/abs/2203.02155.

[^sutton1991]: Richard S. Sutton, "Dyna, an Integrated Architecture for Learning, Planning, and Reacting," *ACM SIGART Bulletin* 2, no. 4 (1991): 160–163, https://doi.org/10.1145/122344.122377.

[^ha2018]: David Ha and Jürgen Schmidhuber, "World Models," arXiv:1803.10122 (2018), https://arxiv.org/abs/1803.10122.

[^silver2016]: David Silver et al., "Mastering the Game of Go with Deep Neural Networks and Tree Search," *Nature* 529 (2016): 484–489, https://doi.org/10.1038/nature16961.

[^silver2018]: David Silver et al., "A General Reinforcement Learning Algorithm That Masters Chess, Shogi, and Go through Self-Play," *Science* 362, no. 6419 (2018): 1140–1144, https://doi.org/10.1126/science.aar6404.

[^schrittwieser2020]: Julian Schrittwieser et al., "Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model," *Nature* 588 (2020): 604–609, https://doi.org/10.1038/s41586-020-03051-4.

[^shoham2009]: Yoav Shoham and Kevin Leyton-Brown, *Multiagent Systems: Algorithmic, Game-Theoretic, and Logical Foundations* (Cambridge: Cambridge University Press, 2009).

[^littman1994]: Michael L. Littman, "Markov Games as a Framework for Multi-Agent Reinforcement Learning," in *Proceedings of the Eleventh International Conference on Machine Learning* (1994): 157–163.

[^vinyals2019]: Oriol Vinyals et al., "Grandmaster Level in StarCraft II Using Multi-Agent Reinforcement Learning," *Nature* 575 (2019): 350–354, https://doi.org/10.1038/s41586-019-1724-z.

[^brown2019]: Noam Brown and Tuomas Sandholm, "Superhuman AI for Multiplayer Poker," *Science* 365, no. 6456 (2019): 885–890, https://doi.org/10.1126/science.aay2400.

[^wang2024]: Lei Wang et al., "A Survey on Large Language Model Based Autonomous Agents," *Frontiers of Computer Science* 18 (2024): 186345, arXiv:2308.11432, https://arxiv.org/abs/2308.11432.

[^yao2023]: Shunyu Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models," in *International Conference on Learning Representations* (2023), arXiv:2210.03629, https://arxiv.org/abs/2210.03629.

[^schick2023]: Timo Schick et al., "Toolformer: Language Models Can Teach Themselves to Use Tools," in *Advances in Neural Information Processing Systems 36* (2023), arXiv:2302.04761, https://arxiv.org/abs/2302.04761.

[^park2023]: Joon Sung Park et al., "Generative Agents: Interactive Simulacra of Human Behavior," in *Proceedings of the 36th Annual ACM Symposium on User Interface Software and Technology* (2023), arXiv:2304.03442, https://arxiv.org/abs/2304.03442.

[^jimenez2024]: Carlos E. Jimenez et al., "SWE-bench: Can Language Models Resolve Real-World GitHub Issues?," in *International Conference on Learning Representations* (2024), arXiv:2310.06770, https://arxiv.org/abs/2310.06770.
<!-- /MAGI -->
