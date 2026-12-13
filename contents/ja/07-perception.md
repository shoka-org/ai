# 知覚

<!-- MAGI -->
> この章の本文は AI（MAGI）が出典をもとに書いた初稿で、専門家の査読はまだ受けていません。誤りや古くなった記述は、出典を添えた Issue または Pull Request で指摘してください。

## この章で扱うこと

機械は画像や音をどのように認識するのか。

人間は、目に入った光の模様から物や人や場面を瞬時に見分け、耳に入った空気の振動から言葉や声の主を聞き分ける。
私たちにとってはたやすいこうした**知覚**は、機械にとっては長く非常に難しい課題であった。
計算機にとって、画像は数百万個の数の並びにすぎず、そこから「猫がいる」という意味を取り出すには、膨大な変化（照明、向き、大きさ、背景、隠れ）に負けない規則が必要だからである。

本章では、まず画像認識の発展をたどり、物体の位置や領域を求める物体検出とセグメンテーション、三次元の世界を捉える視覚を扱う。
続いて、音声を文字に変える音声認識と、文字から音声を作る音声合成を説明し、最後に複数の感覚の統合を扱う。

## 画像認識

### 視覚を計算として捉える

マーは、視覚を、網膜の像から世界の三次元的な構造を段階的に復元する情報処理の過程として捉えた[^marr1982]。
マーは、情報処理システムを理解するには、何を計算するのか（計算理論）、どのような表現とアルゴリズムで計算するのか、それを物理的にどう実現するのか、という三つの水準を区別すべきだと論じた[^marr1982]。
この考え方は、コンピュータビジョンだけでなく認知科学にも大きな影響を与えた（第11章参照）。

### 特徴量の設計から学習へ

深層学習以前の画像認識では、人間が設計した**特徴量**を画像から取り出し、それを機械学習の分類器（SVM など、第4章参照）に入力する方法が主流であった。
画像の局所的な輝度の勾配の向きを集計した特徴量などが工夫され、顔の検出などで実用化された。
しかし、どのような特徴量がよいかを人間が考えるには限界があった。

### ImageNet と深層学習

転機となったのは、大規模な画像データセットと深層学習の組み合わせである。
デンらは、単語の意味の階層構造にもとづいて分類した数百万枚の画像からなる **ImageNet** を構築した[^deng2009]。
これを使った画像認識の競技会（ILSVRC）では、1000 種類の物体を分類する課題で手法の性能が競われた[^russakovsky2015]。

2012 年、畳み込みニューラルネットワーク（CNN、第5章参照）を GPU で大規模に学習させた AlexNet が、それまでの手法を大きく上回る精度を示した[^krizhevsky2012]。
以降、ネットワークは深くなり、残差接続をもつ ResNet[^he2016] などによって誤り率はさらに下がった。
この競技会の課題に限れば、機械の誤り率は人間の誤り率の推定値を下回るようになった[^russakovsky2015]。

### Vision Transformer

ドソヴィツキーらは、画像を 16×16 画素などの小さな区画（パッチ）に分割し、それぞれを単語のようなトークンとみなして Transformer（第5章参照）で処理する **Vision Transformer**（ViT）を提案した[^dosovitskiy2021]。
畳み込みのような画像に特有の帰納バイアスをもたないため、少ないデータでは CNN に劣るが、大規模なデータで事前学習すると、CNN と同等以上の性能を示した[^dosovitskiy2021]。
画像と文章を同じ Transformer で扱えることは、マルチモーダルモデル（第6章参照）の発展にもつながった。

### 画像認識の限界

画像認識のモデルは、人間には気づかない小さな変化を加えた画像（敵対的事例）で簡単に誤ることがある（第12章「頑健性」参照）[^szegedy2014]。
また、学習データとは異なる環境（照明、撮影機器、地域など）では性能が落ちることや、物の形よりも表面の質感に頼って判断する傾向があることも指摘されている。

## 物体検出とセグメンテーション

### 課題の種類

画像の理解には、画像全体に一つのラベルをつける分類のほかに、より細かい課題がある。

| 課題 | 出力 | 例 |
| --- | --- | --- |
| 画像分類 | 画像全体のカテゴリ | 「猫の画像」 |
| 物体検出 | 各物体の位置（矩形）とカテゴリ | 画像中のすべての人と車を枠で囲む |
| セマンティックセグメンテーション | 各画素のカテゴリ | 画素ごとに「道路」「歩道」「空」を塗り分ける |
| インスタンスセグメンテーション | 各物体の領域を個別に区別 | 一人ひとりの人の輪郭を別々に切り出す |

### 物体検出

物体検出の方法は、大きく二つの流れに分かれる。

- **二段階の方法**: まず物体がありそうな領域の候補を挙げ、次に各候補を CNN で分類する。ガーシックらの R-CNN がその始まりである[^girshick2014]。
- **一段階の方法**: 画像を一度ネットワークに通すだけで、位置とカテゴリを同時に予測する。レドモンらの YOLO は、高速な検出を可能にし、リアルタイムの応用に道を開いた[^redmon2016]。

物体検出は、自動運転、監視カメラ、製造業での検品、医療画像での病変の発見などに広く使われている。

### セグメンテーション

画素ごとの分類であるセグメンテーションでは、画像を縮小して全体の文脈を捉える部分と、それを元の解像度に戻して細かい位置を復元する部分を組み合わせたネットワークが使われる。
ロネバーガーらの **U-Net** は、縮小の過程で得た細かい情報を、復元の過程に直接つなぐ構造をもち、もともと生物医学の画像のために開発されたが、現在では多くの分野で使われている[^ronneberger2015]。

### 汎用的なセグメンテーション

キリロフらの **Segment Anything** は、大量の画像と領域のデータで学習し、点や枠で指定された任意の物体の領域を切り出せる汎用的なモデルである[^kirillov2023]。
特定のカテゴリに限らず使える基盤モデル（第5章参照）を、画像の分野でも作れることを示した。

## 三次元の視覚

### 奥行きを知る

私たちが生きる世界は三次元であり、ロボットや自動運転車が動くには、物までの距離や形を知る必要がある（第10章参照）。
奥行きを知る方法には、次のようなものがある。

- **ステレオ視**: 二台のカメラの像のずれ（視差）から、三角測量の原理で距離を求める。人間の両眼視と同じ原理である。
- **能動的な計測**: レーザー光を当てて反射までの時間を測る LiDAR や、模様を投影して形を測る方法。
- **単眼からの推定**: 一枚の画像から、深層学習によって奥行きを推定する。

### 運動からの構造復元

異なる位置から撮影した多数の写真から、カメラの位置と、写っている物の三次元の形を同時に復元する技術を、**運動からの構造復元**（structure from motion）と呼ぶ。
これは、観光地の写真からの三次元の再現、地図の作成、文化財のデジタル保存などに使われている。
ロボットが動きながら自分の位置と周囲の地図を同時に推定する SLAM（第10章参照）とも深く関係する。

### ニューラルな三次元表現

ミルデンホールらの **NeRF**（neural radiance fields）は、ある場面を、空間の各点の色と密度を返すニューラルネットワークで表し、多数の視点の写真から学習させることで、撮影していない視点からの写実的な画像を合成できることを示した[^mildenhall2020]。
三次元の形をニューラルネットワークの中に暗黙的に表すこの考え方は、その後の多くの三次元表現の研究を生んだ。

## 音声認識

### 音声認識の課題

**音声認識**は、話し言葉の音声を文字に変換する技術である。
同じ言葉でも、話す人、話す速さ、方言、周囲の雑音、マイクによって音の波形は大きく異なり、単語の切れ目も音声の上ではっきりしない。

### 統計的な方法

長く主流であったのは、音声の特徴量と音素（言葉を構成する音の単位）の関係を表す**音響モデル**、単語の並びの自然さを表す**言語モデル**（第8章参照）、単語と音素の対応を表す発音辞書を組み合わせる方法であった。
音響モデルには、時間とともに変わる状態を確率的に表す隠れマルコフモデルと混合ガウスモデルが使われた。

### 深層学習による転換

ヒントンらは 2012 年、音響モデルの一部を深層ニューラルネットワークに置き換えることで、複数の研究グループが音声認識の誤りを大きく減らしたことを報告した[^hinton2012]。
これは、画像認識の AlexNet と並び、深層学習の有効性を示した初期の代表的な成果である。

その後、音響モデル・発音辞書・言語モデルを分けずに、音声から文字を直接出力する**エンドツーエンド**の方法が発展した。
グレイヴスらの CTC（connectionist temporal classification）は、音声と文字の時間的な対応を前もって与えなくても学習できるようにした[^graves2006]。

### 大規模な弱い教師による学習

ラドフォードらの **Whisper** は、インターネットから集めた約 68 万時間の多言語の音声と、その書き起こしの組で学習した Transformer のモデルである[^radford2023]。
書き起こしには誤りも含まれる（弱い教師）が、データの規模と多様性によって、特定のデータでの調整なしに、さまざまな条件の音声に頑健に対応できることを示した[^radford2023]。

## 音声合成

### 文字から音声へ

**音声合成**（text-to-speech）は、文字から人間らしい音声を作る技術である。
かつては、録音した音声の断片をつなぎ合わせる方法や、音声の特徴量を統計モデルで生成する方法が使われていたが、機械的で不自然な響きが残った。

### ニューラルな音声合成

ファン・デン・オールトらの **WaveNet** は、音声の波形を一つずつ、それまでの波形から予測して生成する自己回帰モデル（第6章参照）で、それまでの方法より自然な音声を合成できることを示した[^vandenoord2016]。
その後、文字から音声の特徴量（スペクトログラムなど）を生成するモデルと、特徴量から波形を作るモデル（ボコーダ）を組み合わせる方法が発展し、人間の声と区別がつきにくい音声が合成できるようになった。

### 応用と懸念

音声合成は、読み上げ、音声アシスタント、声を失った人のための発話支援、多言語への吹き替えなどに使われている。
一方で、わずかな録音から特定の人の声をまねられるようになったことで、なりすましによる詐欺や偽の音声による誤情報などの悪用も懸念されている（第12章「セキュリティと悪用」参照）。

## 複数の感覚の統合

### マルチモーダルな知覚

人間は、唇の動きを見ることで騒がしい場所でも言葉を聞き取りやすくなるように、複数の感覚を統合して世界を知覚している。
機械の知覚でも、画像・音声・言語・センサーの情報を組み合わせることで、一つの感覚だけでは難しい理解が可能になる。

### 言語を介した統合

近年のマルチモーダルな知覚の発展の中心には、言語がある。
画像と説明文の組から共通の表現を学ぶ CLIP[^radford2021] は、画像を言葉で検索したり、言葉で指定したカテゴリで画像を分類したりすることを可能にした（第6章参照）。
大規模言語モデルに画像や音声の入力を加えたモデルは、画像について質問に答える、図表を読み取る、動画の内容を説明するといった課題をこなせるようになっている。

### 身体をもつ知覚へ

ロボットや自動運転車は、カメラ、LiDAR、レーダー、触覚、力のセンサーなど多様なセンサーの情報を統合し、それを行動に結びつける必要がある。
知覚を、行動から切り離された受け身の処理としてではなく、行動と結びついた能動的な過程として捉える視点は、第10章「[ロボティクス](10-robotics.md)」と第11章「[認知科学との接点](11-cognitive-science.md)」で改めて扱う。

[^marr1982]: David Marr, *Vision: A Computational Investigation into the Human Representation and Processing of Visual Information* (San Francisco: W. H. Freeman, 1982).

[^deng2009]: Jia Deng et al., "ImageNet: A Large-Scale Hierarchical Image Database," in *2009 IEEE Conference on Computer Vision and Pattern Recognition* (2009): 248–255, https://doi.org/10.1109/CVPR.2009.5206848.

[^russakovsky2015]: Olga Russakovsky et al., "ImageNet Large Scale Visual Recognition Challenge," *International Journal of Computer Vision* 115 (2015): 211–252, https://doi.org/10.1007/s11263-015-0816-y.

[^krizhevsky2012]: Alex Krizhevsky, Ilya Sutskever, and Geoffrey E. Hinton, "ImageNet Classification with Deep Convolutional Neural Networks," in *Advances in Neural Information Processing Systems 25* (2012): 1097–1105.

[^he2016]: Kaiming He et al., "Deep Residual Learning for Image Recognition," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (2016): 770–778, arXiv:1512.03385, https://arxiv.org/abs/1512.03385.

[^dosovitskiy2021]: Alexey Dosovitskiy et al., "An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale," in *International Conference on Learning Representations* (2021), arXiv:2010.11929, https://arxiv.org/abs/2010.11929.

[^szegedy2014]: Christian Szegedy et al., "Intriguing Properties of Neural Networks," in *International Conference on Learning Representations* (2014), arXiv:1312.6199, https://arxiv.org/abs/1312.6199.

[^girshick2014]: Ross Girshick et al., "Rich Feature Hierarchies for Accurate Object Detection and Semantic Segmentation," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (2014), arXiv:1311.2524, https://arxiv.org/abs/1311.2524.

[^redmon2016]: Joseph Redmon et al., "You Only Look Once: Unified, Real-Time Object Detection," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (2016), arXiv:1506.02640, https://arxiv.org/abs/1506.02640.

[^ronneberger2015]: Olaf Ronneberger, Philipp Fischer, and Thomas Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," in *Medical Image Computing and Computer-Assisted Intervention – MICCAI 2015* (2015), arXiv:1505.04597, https://arxiv.org/abs/1505.04597.

[^kirillov2023]: Alexander Kirillov et al., "Segment Anything," in *Proceedings of the IEEE/CVF International Conference on Computer Vision* (2023), arXiv:2304.02643, https://arxiv.org/abs/2304.02643.

[^mildenhall2020]: Ben Mildenhall et al., "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis," in *European Conference on Computer Vision* (2020), arXiv:2003.08934, https://arxiv.org/abs/2003.08934.

[^hinton2012]: Geoffrey Hinton et al., "Deep Neural Networks for Acoustic Modeling in Speech Recognition: The Shared Views of Four Research Groups," *IEEE Signal Processing Magazine* 29, no. 6 (2012): 82–97, https://doi.org/10.1109/MSP.2012.2205597.

[^graves2006]: Alex Graves et al., "Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks," in *Proceedings of the 23rd International Conference on Machine Learning* (2006): 369–376, https://doi.org/10.1145/1143844.1143891.

[^radford2023]: Alec Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision," in *Proceedings of the 40th International Conference on Machine Learning* (2023), arXiv:2212.04356, https://arxiv.org/abs/2212.04356.

[^vandenoord2016]: Aäron van den Oord et al., "WaveNet: A Generative Model for Raw Audio," arXiv:1609.03499 (2016), https://arxiv.org/abs/1609.03499.

[^radford2021]: Alec Radford et al., "Learning Transferable Visual Models from Natural Language Supervision," in *Proceedings of the 38th International Conference on Machine Learning* (2021), arXiv:2103.00020, https://arxiv.org/abs/2103.00020.
<!-- /MAGI -->
