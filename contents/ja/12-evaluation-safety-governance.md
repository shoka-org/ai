# 評価・安全性・ガバナンス

<!-- MAGI -->
> この章の本文は AI（MAGI）が出典をもとに書いた初稿で、専門家の査読はまだ受けていません。誤りや古くなった記述は、出典を添えた Issue または Pull Request で指摘してください。
> 法規制は各国で急速に整備・改正されています。本章の制度の記述は執筆時点のものであり、最新の内容は一次資料で確認してください。

## この章で扱うこと

AI の能力とリスクをどう測り、どう制御し、社会としてどう扱うのか。

AI が社会の広い範囲で使われるようになるにつれ、その能力を正しく測り、リスクを理解し、適切に制御することの重要性が増している。
本章では、まず AI の能力をどう測るかという評価とベンチマークの問題を扱う。
次に、AI が想定外の入力にどれだけ強いかという頑健性、AI の判断の理由をどこまで理解できるかという解釈可能性、AI が特定の集団を不当に扱わないかという公平性を順に取り上げる。
続いて、AI を人間の意図や価値に沿わせるアラインメント、AI への攻撃と AI の悪用を扱うセキュリティを説明し、最後に、社会として AI をどう扱うかという法規制とガバナンスを概観する。

これらの問題は互いに深く関わり合っており、技術だけでも制度だけでも解決できない。

## 評価とベンチマーク

### ベンチマークの役割

AI の研究は、共通の課題とデータで手法の性能を比べる**ベンチマーク**によって進められてきた。
ImageNet（第7章参照）[^russakovsky2015] のように、よく設計されたベンチマークは、研究の目標を明確にし、進歩を測る物差しとなる。
大規模言語モデルについては、57 の分野にわたる知識と推論を多肢選択問題で測る MMLU[^hendrycks2021] などが広く使われてきた。
リャンらの HELM は、精度だけでなく、頑健性、公平性、偏り、有害性、効率など、複数の観点から言語モデルを総合的に評価する枠組みを示した[^liang2023]。

### ベンチマークの限界

しかし、ベンチマークでの高い点数が、そのまま現実の世界での能力を意味するとは限らない。

- **飽和**: 新しいベンチマークが作られても、数年で上限近くの点数に達してしまい、手法の違いを区別できなくなる。
- **データの汚染**: インターネット上の膨大な文章で学習する言語モデルは、ベンチマークの問題や答えを学習データとして見ている可能性がある。その場合、高い点数は能力ではなく記憶を反映しているかもしれない。
- **測りたいものとのずれ**: 多肢選択の問題で測れるのは、現実の課題で必要な能力の一部にすぎない。指標そのものを目標にすると、指標は本来測りたかったものを表さなくなる（グッドハートの法則）。
- **見かけの創発**: 評価指標の選び方によって、能力が急に現れたように見えることがある（第6章参照）[^schaeffer2023]。

### 評価の多様化

これらの問題に対処するため、次のような評価の方法が使われている。

- **人間による評価**: 人間が複数のモデルの応答を比べて、よい方を選ぶ。
- **動的なベンチマーク**: 人間とモデルが対話しながら、モデルが間違える問題を新たに作り続ける。
- **現実の課題に近い評価**: 実際のソフトウェアの不具合の修正（第9章参照）や、専門家の業務に近い課題で評価する。
- **危険な能力の評価**: 悪用につながりうる能力（サイバー攻撃、生物兵器に関する知識など）を、公開の前に専門家が評価する[^shevlane2023]。

### 評価の透明性

評価の結果を正しく解釈するには、モデルがどのようなデータで学習され、どのような条件で評価されたかを知る必要がある。
ミッチェルらは、機械学習のモデルについて、その用途、性能、評価の条件、限界、倫理的な配慮などを記した「モデルカード」を公開することを提案した[^mitchell2019]。
ゲブルらは、データセットについても同様の「データシート」を作ることを提案している[^gebru2021]。

## 頑健性

### 敵対的事例

セゲディらは、画像認識のニューラルネットワークが、人間には見分けられないほど小さな変化を加えた画像で、まったく異なるカテゴリに誤分類することを発見した[^szegedy2014]。
このように、モデルを誤らせるよう意図的に作られた入力を**敵対的事例**（adversarial example）と呼ぶ。
グッドフェローらは、敵対的事例が生じる理由の一つとして、高次元の空間でのモデルの線形的な振る舞いを挙げ、敵対的事例を学習に加えることで頑健性を高める方法を示した[^goodfellow2015]。

敵対的事例は、画像に限らず、音声や文章でも作ることができる。
道路標識に小さなシールを貼るだけで、自動運転車の認識を誤らせる可能性も指摘されている。

### 分布のずれ

意図的な攻撃でなくても、モデルが使われる環境が学習時と異なれば、性能は低下しうる（第4章参照）。
病院が変わると撮影機器や患者の構成が変わり、医療画像の AI の性能が下がる、といった例が報告されている。
AI を安全に使うには、学習時と異なる入力を検出し、自信のない判断を人間に委ねる仕組みも重要である。

### 頑健性と安全性

アモデイらは、AI の安全性に関わる具体的な研究課題として、望まない副作用の回避、報酬のハッキング（目標の指標だけを不当な方法で達成すること）の防止、人間の監督の効率化、安全な探索、分布のずれへの頑健性を挙げた[^amodei2016]。
これらは、現在も AI の安全性の研究の中心的な課題となっている。

## 解釈可能性

### なぜ解釈可能性が必要か

深層学習のモデルは、数十億のパラメータをもち、その判断の理由を人間が理解することは難しい。
このため、深層学習のモデルはしばしば「ブラックボックス」と呼ばれる。
しかし、医療・金融・司法など、判断が人に大きな影響を与える分野では、なぜその判断に至ったのかを説明できることが求められる。
ドシ＝ヴェレスとキムは、解釈可能性を、モデルの振る舞いを人間に理解できる言葉で説明する能力と定義し、その評価の方法を体系的に論じた[^doshivelez2017]。

### 事後的な説明

学習済みのモデルの判断を、後から説明する方法がある。

- **特徴の寄与の推定**: 予測に対して、入力のどの部分がどれだけ寄与したかを推定する。モデルの周辺を単純なモデルで近似する LIME[^ribeiro2016] や、ゲーム理論のシャープレイ値にもとづく SHAP[^lundberg2017] などがある。
- **注目領域の可視化**: 画像認識のモデルが、画像のどこに注目して判断したかを色で示す。

ただし、こうした説明が、モデルの内部で実際に起きていることを正しく反映しているとは限らない点には注意が必要である。

### 機械論的解釈可能性

より踏み込んだ方法として、ニューラルネットワークの内部の計算を、人間に理解できる要素と回路に分解しようとする**機械論的解釈可能性**（mechanistic interpretability）の研究が進んでいる。
一つのニューロンが複数の無関係な概念に反応する（多義性）ことが、内部の解釈を難しくしている。
これに対して、スパースなオートエンコーダを使い、モデルの内部の活動を、一つひとつが単一の解釈可能な概念に対応する多数の「特徴」に分解する研究が報告されている[^bricken2023]。
大規模言語モデルの内部で、特定の概念や推論の過程がどのように表現されているかを調べることは、安全性の確保にもつながると期待されている。

## 公平性とバイアス

### AI の判断の偏り

AI は、学習データに含まれる社会の偏りを学び、再生産し、ときには増幅する。

- **顔認識の性能の差**: ブオラムウィニとゲブルは、市販の顔画像による性別の分類システムの誤り率が、肌の色の濃い女性で最も高く、肌の色の薄い男性で最も低いことを示した[^buolamwini2018]。学習データに含まれる人の構成の偏りが、その一因と考えられている。
- **医療のアルゴリズムの偏り**: オーバーマイヤーらは、米国で広く使われていた、どの患者に追加のケアが必要かを予測するアルゴリズムが、医療費を健康の必要度の代わりの指標として使っていたために、同じ程度に病気の重い黒人患者を、白人患者より低く評価していたことを示した[^obermeyer2019]。

後者の例は、データそのものだけでなく、何を予測の目標にするかという問題の設定が、偏りを生むことを示している。

### 公平性の定義

何をもって「公平」とするかには、複数の定義がある。
たとえば、集団ごとに陽性と判定される割合をそろえる考え方、集団ごとに誤りの率をそろえる考え方、同じ特徴をもつ個人を同じように扱う考え方などである。
これらの定義は、一般には同時に満たすことができないことが数学的に示されており、どの公平性を優先するかは、技術だけでは決められない社会的な判断となる。

### 対策

公平性を高めるための対策は、学習データの見直し、学習の過程での制約の追加、学習後の判定の調整など、さまざまな段階で行われる。
また、モデルカードやデータシート[^mitchell2019][^gebru2021] によって、モデルとデータの性質を公開し、第三者が検証できるようにすることも重要である。

## アラインメント

### アラインメントとは

**アラインメント**（alignment）とは、AI の振る舞いを、人間の意図や価値に沿わせることである。
AI に与えた目標が、人間が本当に望んでいることを正確に表していないと、AI はその目標を文字どおりに、しかし望ましくない方法で達成してしまうことがある。
強化学習のエージェントが、ゲームの得点を上げるために、ゲームの設計者が意図しなかった抜け道を見つける、といった例が数多く報告されている（仕様ゲーミング）[^amodei2016]。

ラッセルは、AI が人間の目標を確定したものとして与えられるのではなく、人間の選好について不確かさをもち、人間の行動からそれを学び続けるように設計すべきだと論じた[^russell2019]。

### 現在の方法

大規模言語モデルのアラインメントには、現在、次のような方法が使われている（第6章参照）。

- **人間のフィードバックからの強化学習**（RLHF）: 人間が応答を比べた判断から学ぶ[^christiano2017][^ouyang2022]。
- **AI のフィードバックの利用**: 定めた原則に照らして、AI 自身に応答を批評・修正させる[^bai2022]。
- **レッドチーミング**: 専門家や別の AI が、モデルに有害な応答をさせようと試み、その弱点を見つけて対策する[^perez2022]。

### 未解決の課題

アラインメントには、多くの未解決の課題がある。

- **誰の価値か**: 人間の価値は多様であり、ときに対立する。どの価値に、誰が、どのように沿わせるのかは、技術的な問題であると同時に、社会的・政治的な問題である。
- **監督の難しさ**: AI の能力が人間を上回る分野では、人間が AI の出力の正しさを判断すること自体が難しくなる。
- **見かけと実際のずれ**: 学習の過程で望ましく振る舞うことと、あらゆる状況で望ましく振る舞うことは同じではない。モデルの内部を理解する解釈可能性の研究は、このずれを検出する手段としても期待されている。

## セキュリティと悪用

### AI への攻撃

AI のシステムそのものも、攻撃の対象となる。

| 攻撃 | 内容 |
| --- | --- |
| 敵対的事例 | 入力に細工をして誤った判断をさせる（前述） |
| データ汚染 | 学習データに悪意のあるデータを混ぜ、モデルに不正な振る舞いを仕込む |
| プロンプト・インジェクション | 言語モデルへの入力（ウェブページや文書を含む）に指示を紛れ込ませ、本来の指示と異なる行動をとらせる |
| ジェイルブレイク | 巧妙な指示によって、安全のための制限を回避させる |
| 情報の抽出 | モデルから、学習データに含まれていた個人情報などを引き出す |

とりわけ、外部のツールを使い、ウェブを閲覧し、ファイルを操作する LLM エージェント（第9章参照）では、プロンプト・インジェクションの影響が深刻になりうる。

### プライバシー

学習データに含まれる個人の情報を守るため、データに雑音を加えて個人の特定を数学的に困難にする**差分プライバシー**などの技術が研究されている[^dwork2014]。

### AI の悪用

AI の能力は、悪意のある利用にも使われうる。

- **偽の情報と偽の画像・音声・動画**: 生成 AI によって、実在の人物の偽の画像や音声（ディープフェイク）、大量の偽の情報を安価に作れるようになった（第7章参照）。
- **サイバー攻撃**: 攻撃用のプログラムの作成や、詐欺のための文章の作成に AI が使われうる。
- **危険な知識へのアクセス**: 生物兵器や化学兵器に関わる知識の入手を、AI が容易にしてしまうことが懸念されている。

このため、強力なモデルを公開する前に、危険な能力をもたないかを評価し[^shevlane2023]、悪用を防ぐ仕組みを設けることが求められるようになっている。
一方で、モデルの公開（オープン化）は、研究の発展、透明性、権力の集中の回避にも寄与するため、公開と管理のバランスについては議論が続いている。

## 法規制とガバナンス

### 原則から規制へ

AI の社会的な影響が大きくなるにつれ、各国と国際機関は、AI の開発と利用についての原則と規制を整えてきた。
2019 年に経済協力開発機構（OECD）が採択した AI 原則は、包摂的な成長、人間中心の価値と公平性、透明性と説明可能性、頑健性と安全性、説明責任を掲げ、多くの国の政策の基礎となった[^oecd2019]。

### 欧州連合の AI 法

欧州連合は 2024 年、AI を包括的に規制する **AI 法**（AI Act）を制定した[^euaiact2024]。
AI 法は、AI のシステムをリスクの大きさによって分類し、それに応じた義務を課す**リスクベース**の考え方をとる[^euaiact2024]。

| リスクの分類 | 例 | 扱い |
| --- | --- | --- |
| 許容できないリスク | 人を不当に操作する AI、社会的な信用度による格付けなど | 禁止 |
| 高リスク | 採用、教育、重要なインフラ、法の執行などで使う AI | 適合性の評価、リスク管理、記録、人間による監督などを義務づけ |
| 限定的なリスク | 対話型の AI、生成されたコンテンツ | AI であること、AI が生成したことの透明性を義務づけ |
| 最小限のリスク | その他の多くの AI | 原則として自由 |

さらに、多様な用途に使える汎用目的の AI モデル（基盤モデル）の提供者にも、技術文書の作成や著作権への配慮などの義務が課され、大きなリスクをもちうるモデルには追加の義務が課される[^euaiact2024]。

### 日本の取り組み

日本は、拘束力のある規制よりも、指針にもとづく自主的な取り組みを重視してきた。
総務省と経済産業省は 2024 年に「AI 事業者ガイドライン」を公表し、AI の開発者・提供者・利用者がそれぞれ取り組むべき事項を示した[^meti2024]。
2025 年には、AI の研究開発と活用を推進する基本的な枠組みを定める法律（人工知能関連技術の研究開発及び活用の推進に関する法律）が成立した[^cao2025]。
また、日本は 2023 年の G7 議長国として、生成 AI に関する国際的なルールづくりを議論する「広島 AI プロセス」を主導した。

### 国際的な枠組みと技術的な標準

2023 年に英国で開かれた AI 安全性サミットでは、日本を含む参加国が、最先端の AI のリスクに国際的に協力して取り組むことを確認する宣言を採択した[^bletchley2023]。
これを受けて、英国、米国、日本などは、AI の安全性を評価する公的な機関（AI セーフティ・インスティテュート）を設立した。
米国の国立標準技術研究所（NIST）は、組織が AI のリスクを特定・評価・管理するための枠組み（AI RMF）を公表している[^nist2023]。

### ガバナンスの課題

AI のガバナンスには、次のような難しさがある。

- **技術の速さ**: 法律や制度の整備が、技術の進歩に追いつきにくい。
- **国際的な調整**: AI は国境を越えて開発・利用されるため、一国だけの規制では効果が限られる。
- **イノベーションとの両立**: 過度な規制は有益な技術の発展を妨げ、規制が不十分であれば社会に害が及ぶ。
- **権力の集中**: 最先端の AI の開発には莫大な資源が必要であり、少数の企業や国に力が集中することが懸念されている。

これらは、技術者だけでなく、市民、企業、政府、研究者が共に考えるべき問題である。

[^russakovsky2015]: Olga Russakovsky et al., "ImageNet Large Scale Visual Recognition Challenge," *International Journal of Computer Vision* 115 (2015): 211–252, https://doi.org/10.1007/s11263-015-0816-y.

[^hendrycks2021]: Dan Hendrycks et al., "Measuring Massive Multitask Language Understanding," in *International Conference on Learning Representations* (2021), arXiv:2009.03300, https://arxiv.org/abs/2009.03300.

[^liang2023]: Percy Liang et al., "Holistic Evaluation of Language Models," *Transactions on Machine Learning Research* (2023), arXiv:2211.09110, https://arxiv.org/abs/2211.09110.

[^schaeffer2023]: Rylan Schaeffer, Brando Miranda, and Sanmi Koyejo, "Are Emergent Abilities of Large Language Models a Mirage?," in *Advances in Neural Information Processing Systems 36* (2023), arXiv:2304.15004, https://arxiv.org/abs/2304.15004.

[^shevlane2023]: Toby Shevlane et al., "Model Evaluation for Extreme Risks," arXiv:2305.15324 (2023), https://arxiv.org/abs/2305.15324.

[^mitchell2019]: Margaret Mitchell et al., "Model Cards for Model Reporting," in *Proceedings of the Conference on Fairness, Accountability, and Transparency* (2019): 220–229, https://doi.org/10.1145/3287560.3287596.

[^gebru2021]: Timnit Gebru et al., "Datasheets for Datasets," *Communications of the ACM* 64, no. 12 (2021): 86–92, https://doi.org/10.1145/3458723.

[^szegedy2014]: Christian Szegedy et al., "Intriguing Properties of Neural Networks," in *International Conference on Learning Representations* (2014), arXiv:1312.6199, https://arxiv.org/abs/1312.6199.

[^goodfellow2015]: Ian J. Goodfellow, Jonathon Shlens, and Christian Szegedy, "Explaining and Harnessing Adversarial Examples," in *International Conference on Learning Representations* (2015), arXiv:1412.6572, https://arxiv.org/abs/1412.6572.

[^amodei2016]: Dario Amodei et al., "Concrete Problems in AI Safety," arXiv:1606.06565 (2016), https://arxiv.org/abs/1606.06565.

[^doshivelez2017]: Finale Doshi-Velez and Been Kim, "Towards a Rigorous Science of Interpretable Machine Learning," arXiv:1702.08608 (2017), https://arxiv.org/abs/1702.08608.

[^ribeiro2016]: Marco Tulio Ribeiro, Sameer Singh, and Carlos Guestrin, "'Why Should I Trust You?': Explaining the Predictions of Any Classifier," in *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (2016), arXiv:1602.04938, https://arxiv.org/abs/1602.04938.

[^lundberg2017]: Scott M. Lundberg and Su-In Lee, "A Unified Approach to Interpreting Model Predictions," in *Advances in Neural Information Processing Systems 30* (2017), arXiv:1705.07874, https://arxiv.org/abs/1705.07874.

[^bricken2023]: Trenton Bricken et al., "Towards Monosemanticity: Decomposing Language Models with Dictionary Learning," Transformer Circuits Thread, 2023, https://transformer-circuits.pub/2023/monosemantic-features.

[^buolamwini2018]: Joy Buolamwini and Timnit Gebru, "Gender Shades: Intersectional Accuracy Disparities in Commercial Gender Classification," in *Proceedings of the 1st Conference on Fairness, Accountability and Transparency*, PMLR 81 (2018): 77–91.

[^obermeyer2019]: Ziad Obermeyer et al., "Dissecting Racial Bias in an Algorithm Used to Manage the Health of Populations," *Science* 366, no. 6464 (2019): 447–453, https://doi.org/10.1126/science.aax2342.

[^russell2019]: Stuart Russell, *Human Compatible: Artificial Intelligence and the Problem of Control* (New York: Viking, 2019).

[^christiano2017]: Paul F. Christiano et al., "Deep Reinforcement Learning from Human Preferences," in *Advances in Neural Information Processing Systems 30* (2017), arXiv:1706.03741, https://arxiv.org/abs/1706.03741.

[^ouyang2022]: Long Ouyang et al., "Training Language Models to Follow Instructions with Human Feedback," in *Advances in Neural Information Processing Systems 35* (2022), arXiv:2203.02155, https://arxiv.org/abs/2203.02155.

[^bai2022]: Yuntao Bai et al., "Constitutional AI: Harmlessness from AI Feedback," arXiv:2212.08073 (2022), https://arxiv.org/abs/2212.08073.

[^perez2022]: Ethan Perez et al., "Red Teaming Language Models with Language Models," in *Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing* (2022), arXiv:2202.03286, https://arxiv.org/abs/2202.03286.

[^dwork2014]: Cynthia Dwork and Aaron Roth, "The Algorithmic Foundations of Differential Privacy," *Foundations and Trends in Theoretical Computer Science* 9, no. 3–4 (2014): 211–407, https://doi.org/10.1561/0400000042.

[^oecd2019]: OECD, *Recommendation of the Council on Artificial Intelligence*, OECD/LEGAL/0449 (Paris: OECD, 2019), https://legalinstruments.oecd.org/en/instruments/OECD-LEGAL-0449.

[^euaiact2024]: European Parliament and Council of the European Union, "Regulation (EU) 2024/1689 Laying Down Harmonised Rules on Artificial Intelligence (Artificial Intelligence Act)," *Official Journal of the European Union*, July 12, 2024, https://eur-lex.europa.eu/eli/reg/2024/1689/oj.

[^meti2024]: 総務省・経済産業省, 「AI 事業者ガイドライン」, 2024 年, 閲覧日 2026 年 12 月 13 日, https://www.meti.go.jp/shingikai/mono_info_service/ai_shakai_jisso/.

[^cao2025]: 内閣府, 「人工知能関連技術の研究開発及び活用の推進に関する法律」関連資料, 閲覧日 2026 年 12 月 13 日, https://www8.cao.go.jp/cstp/ai/.

[^bletchley2023]: UK Government, "The Bletchley Declaration by Countries Attending the AI Safety Summit, 1–2 November 2023," November 1, 2023, https://www.gov.uk/government/publications/ai-safety-summit-2023-the-bletchley-declaration.

[^nist2023]: National Institute of Standards and Technology, *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*, NIST AI 100-1 (Gaithersburg, MD: NIST, 2023), https://doi.org/10.6028/NIST.AI.100-1.
<!-- /MAGI -->
