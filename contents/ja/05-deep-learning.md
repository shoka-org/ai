# 深層学習

<!-- MAGI -->
> この章の本文は AI（MAGI）が出典をもとに書いた初稿で、専門家の査読はまだ受けていません。誤りや古くなった記述は、出典を添えた Issue または Pull Request で指摘してください。

## この章で扱うこと

多層のニューラルネットワークはなぜ、どのように学習できるのか。

**深層学習**（deep learning）は、多数の層をもつニューラルネットワークを使った機械学習である[^lecun2015]。
2012 年の画像認識での成功（第1章参照）以来、画像・音声・言語・ゲーム・科学など多くの分野で従来の方法を置き換え、現在の AI の中心となっている。

深層学習の特徴は、人間が特徴量を設計する代わりに、データから階層的な**表現**を自動的に学ぶことにある[^lecun2015]。
画像であれば、下の層は線や角を、中間の層はそれらを組み合わせた模様や部品を、上の層は物体全体を表すようになる。

本章では、ニューラルネットワークの基本と、それを学習させる誤差逆伝播法、学習をうまく進めるための最適化と正則化の工夫を説明する。
次に、画像に適した畳み込みニューラルネットワーク、系列を扱うモデル、そして現在の基盤となっている Transformer を扱う。
最後に、表現学習の考え方と、モデルの規模と性能の関係を表すスケーリング則を取り上げる。
全体を詳しく扱った教科書として、グッドフェローらのものがある[^goodfellow2016]。

## ニューラルネットワーク

### 人工ニューロン

ニューラルネットワークの基本単位は、生物の神経細胞を単純化した**人工ニューロン**である（第1章参照）[^mcculloch1943]。
一つのニューロンは、複数の入力にそれぞれ重みを掛けて足し合わせ、バイアスを加え、その結果を**活性化関数**に通して出力する。

活性化関数は、ネットワークに非線形性を与える。
非線形の活性化関数がなければ、層をいくら重ねても全体は一つの線形変換と変わらない。

| 活性化関数 | 形 | 特徴 |
| --- | --- | --- |
| シグモイド | 0 から 1 の間のなめらかな S 字 | 歴史的によく使われたが、層が深いと勾配が消えやすい |
| tanh | −1 から 1 の間の S 字 | シグモイドと同様の問題がある |
| ReLU | 入力が負なら 0、正ならそのまま | 計算が軽く、勾配が消えにくい。深層学習の普及に貢献した[^glorot2011] |
| GELU など | ReLU をなめらかにしたもの | Transformer などで使われる |

### 多層パーセプトロン

ニューロンを層状に並べ、前の層の出力を次の層の入力とするネットワークを**多層パーセプトロン**（全結合ネットワーク）と呼ぶ。
入力を受け取る入力層と、結果を出す出力層の間に、一つ以上の**隠れ層**がある。

隠れ層が一つでも、ニューロンの数を十分に増やせば、どのような連続関数も任意の精度で近似できることが知られている（**普遍近似定理**）[^cybenko1989]。
ただしこの定理は、近似が「可能である」ことを示すだけで、それを学習で見つけられるか、どれだけのニューロンが必要かについては何も述べていない。
実際には、層を深くする方が、少ないパラメータで複雑な関数を効率よく表せることが多い。

## 誤差逆伝播法

### 勾配をどう計算するか

ニューラルネットワークの学習は、損失関数を最小にする重みを、勾配降下法（第2章参照）で探す最適化問題である。
そのためには、膨大な数の重みそれぞれについて、損失の勾配を計算する必要がある。

**誤差逆伝播法**（backpropagation）は、微分の連鎖律を使って、出力層から入力層へと逆向きに勾配を効率よく計算する方法である[^rumelhart1986]。
まず入力から出力へ順に計算を進め（順伝播）、出力での誤差を求める。
次に、その誤差を出力側から入力側へ逆向きに伝え、各層の重みが誤差にどれだけ寄与したかを計算する（逆伝播）。
この計算量は順伝播とほぼ同じ程度であり、どれほど多くの重みがあっても効率よく勾配が求まる。

ラメルハート、ヒントン、ウィリアムズは 1986 年、この方法で隠れ層が意味のある内部の表現を学習できることを示した[^rumelhart1986]。

### 自動微分

現在の深層学習のソフトウェア（PyTorch、JAX など）は、計算の手順を記録し、誤差逆伝播法を自動的に行う**自動微分**の機能をもつ。
研究者は、損失を計算する手順を書くだけで、その勾配を自動的に得られる。
これによって、新しいモデルの試作が非常に容易になった。

### 勾配消失と勾配爆発

層が深くなると、逆伝播の過程で勾配が層ごとに掛け合わされるため、勾配が指数関数的に小さくなったり（**勾配消失**）、大きくなったり（**勾配爆発**）する問題が生じる。
これは、長く深いネットワークの学習を難しくしてきた主な原因である。
ReLU などの活性化関数、重みの初期化の工夫、後述の正規化や残差接続などが、この問題を和らげている。

## 最適化と正則化

### 最適化の工夫

深層学習では、確率的勾配降下法（第2章参照）を基本に、学習を速く安定させるさまざまな工夫が使われる。

- **モーメンタム**: 過去の勾配の方向を「慣性」として加味し、振動を抑えて速く進む。
- **適応的な学習率**: パラメータごとに学習率を自動で調整する。キングマとバの **Adam** は、勾配の平均と二乗の平均の推定値を使う方法で、現在最も広く使われている最適化手法の一つである[^kingma2015]。
- **学習率のスケジュール**: 学習の初めに学習率を徐々に上げ（ウォームアップ）、その後徐々に下げる。

### 正規化

層の間を流れる値の分布が学習中に変わると、学習が不安定になる。
これを防ぐため、値の平均と分散をそろえる**正規化**が使われる。
イオッフェとセゲディの**バッチ正規化**は、ミニバッチの中での統計量で正規化する方法で、学習を大きく安定させた[^ioffe2015]。
Transformer では、各サンプルの中で正規化する**層正規化**が使われる。

### 正則化

深層学習のモデルは、パラメータの数が学習データの数を上回ることも多く、過学習（第4章参照）への対策が重要である。

- **ドロップアウト**: 学習中に、ランダムに選んだニューロンを一時的に無効にする。多数の異なるネットワークを同時に学習させることに似た効果があり、過学習を抑える[^srivastava2014]。
- **重み減衰**: 重みが大きくなりすぎないよう、罰則を加える（L2 正則化にあたる）。
- **データ拡張**: 画像を回転・反転・切り抜きするなどして、学習データを人工的に増やす。
- **早期終了**: 検証データでの性能が悪化し始めたところで学習を止める。

## 畳み込みニューラルネットワーク

### 視覚野からの着想

**畳み込みニューラルネットワーク**（convolutional neural network, CNN）は、画像の処理に特化したネットワークである。
その着想は、ネコの視覚野で、視野の狭い範囲の特定の向きの線に反応する神経細胞を発見したヒューベルとウィーゼルの研究にさかのぼる[^hubel1962]。
福島邦彦のネオコグニトロンは、この知見をもとに、局所的な特徴を抽出する層と、位置のずれを吸収する層を交互に重ねた多層のモデルであった[^fukushima1980]。
ルカンらは、これに誤差逆伝播法による学習を組み合わせ、手書き数字の認識で高い性能を示した[^lecun1998]。

### 畳み込みとプーリング

CNN は、主に次の二種類の層からなる。

- **畳み込み層**: 小さな重みの窓（フィルタ）を画像の上で少しずつずらしながら、各位置で内積を計算する。同じフィルタを画像のあらゆる位置で使い回す（重みの共有）ため、パラメータが少なくてすみ、物の位置がずれても同じように検出できる。
- **プーリング層**: 小さな領域の値をまとめて（最大値をとるなど）画像を縮小し、位置の小さなずれに強くする。

こうした構造は、「近くの画素どうしは関係が深い」「物の位置が変わっても同じ物である」という画像の性質に合った帰納バイアス（第4章参照）を、ネットワークに組み込んだものと言える。

### 深くする工夫

2012 年の AlexNet の成功の後、CNN はより深くなっていった[^krizhevsky2012]。
しかし、単に層を重ねるだけでは、深くするほどかえって学習がうまくいかなくなる。
ヒーらの **ResNet** は、層の出力に入力をそのまま足し合わせる**残差接続**（スキップ接続）を導入し、100 層を超える非常に深いネットワークの学習を可能にした[^he2016]。
残差接続は、勾配が層を飛び越えて伝わる道を作ることで勾配消失を和らげ、現在では Transformer を含むほとんどの深いネットワークで使われている。

## 系列モデル

### リカレントニューラルネットワーク

文章・音声・時系列のように、順序をもつデータ（系列）を扱うには、過去の情報を覚えておく仕組みが必要である。
**リカレントニューラルネットワーク**（RNN）は、各時刻の入力と、前の時刻の自分の状態（隠れ状態）から、新しい状態を計算する。
隠れ状態が、それまでの系列の要約として働く。

### LSTM

単純な RNN は、長い系列では勾配消失のために、遠い過去の情報を学習できない。
ホッホライターとシュミットフーバーの **LSTM**（long short-term memory）は、情報をどれだけ保持し、どれだけ忘れ、どれだけ出力するかを制御する「ゲート」をもつ記憶のセルによって、この問題を和らげた[^hochreiter1997]。
LSTM は、音声認識や機械翻訳などで長く標準的な手法であった。

### 系列から系列へ

機械翻訳のように、ある系列を別の系列に変換する課題では、入力の系列を一つのベクトルに要約する**エンコーダ**と、そこから出力の系列を生成する**デコーダ**を組み合わせるモデルが使われた[^sutskever2014]。
しかし、長い文を一つのベクトルに押し込めることには限界があった。
バダナウらは、出力の各単語を生成するときに、入力のどの部分に注目するかを学習する**注意機構**（attention）を導入し、翻訳の性能を大きく改善した[^bahdanau2015]。
この注意機構が、次の Transformer の中心となる。

## Transformer

### 注意だけで十分

2017 年、ヴァスワニらは、RNN を使わず注意機構だけで系列を処理する **Transformer** を提案した[^vaswani2017]。
論文の題名「Attention Is All You Need」が示すとおり、Transformer は、系列の中のすべての要素どうしの関係を、注意機構によって直接計算する。

### 自己注意

Transformer の中心は**自己注意**（self-attention）である。
系列の各要素（例えば単語）は、三つのベクトルに変換される。

- **クエリ**（query）: 自分が何を探しているか
- **キー**（key）: 自分が何を持っているか
- **バリュー**（value）: 自分が渡す情報

各要素は、自分のクエリと他のすべての要素のキーの内積から「どれだけ注目するか」の重みを計算し、その重みでバリューを足し合わせて、新しい表現を作る[^vaswani2017]。
これによって、「それ」という代名詞が文の前の方のどの名詞を指すかといった、離れた要素どうしの関係を直接捉えられる。
注目の仕方を複数並行して学ぶ**マルチヘッド注意**によって、文法的な関係や意味的な関係など、異なる種類の関係を同時に扱える。

### 構造

Transformer は、自己注意の層と、各要素ごとに適用する全結合の層を、残差接続と層正規化とともに何層も重ねたものである[^vaswani2017]。
自己注意は要素の順序を区別しないため、各要素の位置を表す情報（位置符号化）を加える。

### なぜ成功したか

Transformer が広く使われるようになった理由として、次の点が挙げられる。

- **並列計算**: RNN は時刻ごとに順番に計算する必要があるが、Transformer は系列全体を一度に計算できるため、GPU で効率よく学習できる。
- **長距離の依存関係**: 離れた要素どうしが、一回の注意で直接つながる。
- **汎用性**: 文章だけでなく、画像を小さな区画に分けて系列とみなす Vision Transformer（第7章参照）、音声、タンパク質の配列など、さまざまなデータに同じ構造が使える。

一方、自己注意の計算量は系列の長さの二乗で増えるため（第2章参照）、非常に長い系列を効率よく扱うための改良が研究されている。

## 表現学習

### よい表現とは

深層学習の本質は、課題を解きやすくするデータの**表現**を学ぶことにある[^bengio2013]。
ベンジオらは、よい表現の条件として、データの背後にある変動の要因を分離して捉えること、多くの課題で共通に役立つことなどを挙げている[^bengio2013]。

### 埋め込み

単語のような離散的な記号を、意味を反映した連続的なベクトルで表したものを**埋め込み**（embedding）と呼ぶ。
ミコロフらの word2vec は、周りの単語から単語を予測する簡単な課題で学習した埋め込みが、「王 − 男 + 女 ≈ 女王」のような意味の関係をベクトルの演算として表すことを示した[^mikolov2013]（第8章参照）。

### オートエンコーダと対照学習

ラベルなしのデータから表現を学ぶ方法として、次のようなものがある。

- **オートエンコーダ**: 入力を低次元の表現に圧縮し、そこから入力を復元するように学習する。
- **対照学習**: 同じデータから作った二つの見え方（例えば同じ画像の異なる切り抜き）の表現は近づけ、異なるデータの表現は遠ざけるように学習する。画像と文章の組を使った CLIP は、その代表である（第6章参照）[^radford2021]。

### 事前学習と転移

大量のデータで汎用的な表現を事前に学習し、それを個別の課題に転用（**ファインチューニング**）するという方法が、現在の深層学習の標準的な使い方となっている。
こうした大規模な事前学習済みのモデルは、多くの課題の土台となることから**基盤モデル**（foundation model）と呼ばれる[^bommasani2021]。

## スケーリング則

### 規模と性能の関係

深層学習の性能は、モデルの大きさ（パラメータ数）、学習データの量、学習に使う計算量を増やすほど向上する傾向がある。
カプランらは、言語モデルの損失が、これら三つの量それぞれに対して**べき乗則**に従って滑らかに減少することを示した[^kaplan2020]。
これを**スケーリング則**と呼ぶ。
スケーリング則は、より大きなモデルにどれだけの性能が期待できるかを、小さな実験から予測することを可能にした。

### 計算資源の最適な配分

限られた計算量のもとで、モデルの大きさとデータの量をどう配分するのが最適かも研究された。
ホフマンらは、それまでの大規模言語モデルの多くはデータの量に比べてモデルが大きすぎたことを示し、モデルの大きさと学習データの量を同じ割合で増やすべきだと論じた[^hoffmann2022]。
この知見にもとづく Chinchilla は、より小さなモデルでより大きなモデルを上回る性能を示した[^hoffmann2022]。

### スケーリングの意味と限界

スケーリング則は、深層学習の進歩の多くが、新しいアイデアだけでなく、計算資源とデータの増大によってもたらされてきたことを示している。
一方で、次のような論点も議論されている。

- **データの枯渇**: 学習に使える質の高い文章データには限りがある。
- **費用と環境負荷**: 大規模なモデルの学習には、莫大な計算資源とエネルギーが必要である[^strubell2019]（第12章参照）。
- **損失と能力の関係**: 損失が滑らかに減ることと、特定の能力がいつ現れるかの関係は単純ではない（第6章「限界と課題」参照）。
- **学習から推論へ**: 学習時の計算だけでなく、推論時により多くの計算（思考の過程を長く生成するなど）を使うことで性能を上げる方向も注目されている。

[^lecun2015]: Yann LeCun, Yoshua Bengio, and Geoffrey Hinton, "Deep Learning," *Nature* 521 (2015): 436–444, https://doi.org/10.1038/nature14539.

[^goodfellow2016]: Ian Goodfellow, Yoshua Bengio, and Aaron Courville, *Deep Learning* (Cambridge, MA: MIT Press, 2016).

[^mcculloch1943]: Warren S. McCulloch and Walter Pitts, "A Logical Calculus of the Ideas Immanent in Nervous Activity," *Bulletin of Mathematical Biophysics* 5 (1943): 115–133, https://doi.org/10.1007/BF02478259.

[^glorot2011]: Xavier Glorot, Antoine Bordes, and Yoshua Bengio, "Deep Sparse Rectifier Neural Networks," in *Proceedings of the 14th International Conference on Artificial Intelligence and Statistics*, PMLR 15 (2011): 315–323.

[^cybenko1989]: George Cybenko, "Approximation by Superpositions of a Sigmoidal Function," *Mathematics of Control, Signals and Systems* 2 (1989): 303–314, https://doi.org/10.1007/BF02551274.

[^rumelhart1986]: David E. Rumelhart, Geoffrey E. Hinton, and Ronald J. Williams, "Learning Representations by Back-Propagating Errors," *Nature* 323 (1986): 533–536, https://doi.org/10.1038/323533a0.

[^kingma2015]: Diederik P. Kingma and Jimmy Ba, "Adam: A Method for Stochastic Optimization," in *International Conference on Learning Representations* (2015), arXiv:1412.6980, https://arxiv.org/abs/1412.6980.

[^ioffe2015]: Sergey Ioffe and Christian Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift," in *Proceedings of the 32nd International Conference on Machine Learning* (2015), arXiv:1502.03167, https://arxiv.org/abs/1502.03167.

[^srivastava2014]: Nitish Srivastava et al., "Dropout: A Simple Way to Prevent Neural Networks from Overfitting," *Journal of Machine Learning Research* 15 (2014): 1929–1958.

[^hubel1962]: David H. Hubel and Torsten N. Wiesel, "Receptive Fields, Binocular Interaction and Functional Architecture in the Cat's Visual Cortex," *Journal of Physiology* 160, no. 1 (1962): 106–154, https://doi.org/10.1113/jphysiol.1962.sp006837.

[^fukushima1980]: Kunihiko Fukushima, "Neocognitron: A Self-Organizing Neural Network Model for a Mechanism of Pattern Recognition Unaffected by Shift in Position," *Biological Cybernetics* 36 (1980): 193–202, https://doi.org/10.1007/BF00344251.

[^lecun1998]: Yann LeCun et al., "Gradient-Based Learning Applied to Document Recognition," *Proceedings of the IEEE* 86, no. 11 (1998): 2278–2324, https://doi.org/10.1109/5.726791.

[^krizhevsky2012]: Alex Krizhevsky, Ilya Sutskever, and Geoffrey E. Hinton, "ImageNet Classification with Deep Convolutional Neural Networks," in *Advances in Neural Information Processing Systems 25* (2012): 1097–1105.

[^he2016]: Kaiming He et al., "Deep Residual Learning for Image Recognition," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (2016): 770–778, arXiv:1512.03385, https://arxiv.org/abs/1512.03385.

[^hochreiter1997]: Sepp Hochreiter and Jürgen Schmidhuber, "Long Short-Term Memory," *Neural Computation* 9, no. 8 (1997): 1735–1780, https://doi.org/10.1162/neco.1997.9.8.1735.

[^sutskever2014]: Ilya Sutskever, Oriol Vinyals, and Quoc V. Le, "Sequence to Sequence Learning with Neural Networks," in *Advances in Neural Information Processing Systems 27* (2014), arXiv:1409.3215, https://arxiv.org/abs/1409.3215.

[^bahdanau2015]: Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio, "Neural Machine Translation by Jointly Learning to Align and Translate," in *International Conference on Learning Representations* (2015), arXiv:1409.0473, https://arxiv.org/abs/1409.0473.

[^vaswani2017]: Ashish Vaswani et al., "Attention Is All You Need," in *Advances in Neural Information Processing Systems 30* (2017), arXiv:1706.03762, https://arxiv.org/abs/1706.03762.

[^bengio2013]: Yoshua Bengio, Aaron Courville, and Pascal Vincent, "Representation Learning: A Review and New Perspectives," *IEEE Transactions on Pattern Analysis and Machine Intelligence* 35, no. 8 (2013): 1798–1828, https://doi.org/10.1109/TPAMI.2013.50.

[^mikolov2013]: Tomas Mikolov et al., "Efficient Estimation of Word Representations in Vector Space," arXiv:1301.3781 (2013), https://arxiv.org/abs/1301.3781.

[^radford2021]: Alec Radford et al., "Learning Transferable Visual Models from Natural Language Supervision," in *Proceedings of the 38th International Conference on Machine Learning* (2021), arXiv:2103.00020, https://arxiv.org/abs/2103.00020.

[^bommasani2021]: Rishi Bommasani et al., "On the Opportunities and Risks of Foundation Models," arXiv:2108.07258 (2021), https://arxiv.org/abs/2108.07258.

[^kaplan2020]: Jared Kaplan et al., "Scaling Laws for Neural Language Models," arXiv:2001.08361 (2020), https://arxiv.org/abs/2001.08361.

[^hoffmann2022]: Jordan Hoffmann et al., "Training Compute-Optimal Large Language Models," arXiv:2203.15556 (2022), https://arxiv.org/abs/2203.15556.

[^strubell2019]: Emma Strubell, Ananya Ganesh, and Andrew McCallum, "Energy and Policy Considerations for Deep Learning in NLP," in *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics* (2019): 3645–3650, arXiv:1906.02243, https://arxiv.org/abs/1906.02243.
<!-- /MAGI -->
