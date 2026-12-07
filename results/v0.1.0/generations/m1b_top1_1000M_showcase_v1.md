# 生成記録 m1b_top1 / 1000M トークン（step 7630）/ showcase_v1

事前学習のみのモデル（指示学習なし）。プロンプトは文章補完形式。

## ja_logic_syllogism (logic)
**prompt:** `'すべての鳥には羽がある。ペンギンは鳥である。したがって、ペンギンには'`

- greedy: `'羽がない。ペンギンは羽がない。ペンギンは羽がない。ペンギンは羽がない。ペンギンは羽がない。ペンギンは羽がない。ペンギンは羽がない。ペンギンは羽がない。ペンギンは羽がない。ペンギンは羽がない。ペンギンは羽がない。ペンギンは羽がない。ペンギンは羽がない。ペンギンは羽がない。ペンギンは羽がない。ペンギンは羽がない。ペンギンは'`
- sample_t0.7: `'羽がない。鳥類が羽がある可能性もある。また、鳥類が羽がない可能性もある。\n\n鳥類が羽がない場合、その羽を羽にするのは困難である。たとえば、この羽は羽がないことで羽が羽を羽にする可能性がある。羽がない羽は羽がないため羽がない可能性がある。羽がない羽は羽がない可能性がある。羽がない羽は羽がないため羽がない可能性がある。\n\nまた、鳥類が羽がない羽ならば'`

## ja_logic_order (logic)
**prompt:** `'太郎は花子より背が高い。花子は次郎より背が高い。3人の中で一番背が高いのは'`

- greedy: `'、1人だけである。3人とも背が低い。3人とも背が低い。3人とも背が低い。3人とも背が低い。3人とも背が低い。3人とも背が低い。3人とも背が低い。3人とも背が低い。3人とも背が低い。3人とも背が低い。3人とも背が低い。3人とも背が低い。3人とも背が低い。3人とも背が低い。3人とも背が低い。'`
- sample_t0.7: `'、実は2人目の男。だが、この2人はそれぞれ3人目の男。この男、実は役人、つまり、3人目の男。そして、この2人は男ではなく、4人目の男。そして、この4人は男である。 3人目の男、しかも、6人目の男。 6人目の男、しかも、5人目の男。 3人目の男、つまり、7人目の男。 3人目の'`

## en_logic_syllogism (logic)
**prompt:** `'All mammals breathe air. A whale is a mammal. Therefore, a whale'`

- greedy: `' is a mammal. The whale is a mammal. The whale is a mammal. The whale is a mammal. The whale is a mammal. The whale is a mammal. The whale is a mammal. The whale is a mammal. The whale is a mammal. The whale is a mammal. The whale is a mammal. The whale is a mammal. The whale'`
- sample_t0.7: `' breathes air, but not air. The same animal is a whale. The same animal is a whale. Therefore, the same animal is a whale.'`

## en_logic_order (logic)
**prompt:** `'Tom is older than Anna. Anna is older than Ben. The youngest of the three is'`

- greedy: `' Anna. Anna is older than Ben. Anna is older than Ben. The youngest of the three is Anna. Anna is older than Ben. The youngest of the three is Anna. Anna is older than Ben. The youngest of the three is Anna. Anna is older than Ben. The youngest of the three is Anna. Anna is older than Ben. The youngest of the three is Anna. Anna is older than Ben. The youngest of the three is'`
- sample_t0.7: `" Beth. She was born in 1959 and had a long history with her father. She was a former mining engineer and worked at the Tehreek Boys' Club of Aix-en-Provence, later known as the Tehreek Boys' Club of Aix-en-Provence. She was also a mining engineer and worked as a mining engineer. She worked at the Tehreek Boys' Club of Aix-en-"`

## ja_know_history (knowledge)
**prompt:** `'江戸幕府を開いたのは'`

- greedy: `'、1919年（大正8年）12月1日、東京大空襲で被災した東京大空襲で、東京大空襲は1920年（大正9年）12月1日、東京大空襲は1921年（大正10年）12月1日、東京大空襲は1922年（大正11年）12月1日、東京大空襲は19'`
- sample_t0.7: `'1971年（昭和46年）のことだった。1972年（昭和47年）には、東京都世田谷区の松濤小学校に避難していた小山文夫らが、同小学校に避難していた宮城中学校を、宮城県仙台市の宮城県立仙台高等学校に避難していた。小山家は、1973年（昭和48年）に、宮城県仙台市立北山中学校を、同中学校に避難していた小森一夫・三'`

## ja_know_science (knowledge)
**prompt:** `'水は酸素と'`

- greedy: `'酸素を運ぶため、酸素と酸素を運ぶため、酸素と酸素を運ぶため、酸素と酸素を運ぶため、酸素と酸素を運ぶため、酸素と酸素を運ぶため、酸素と酸素を運ぶため、酸素と酸素を運ぶため、酸素と酸素を運ぶため、酸素と酸素を運ぶため、酸素と酸素を運ぶため、酸素と酸素を運ぶため、酸素と酸素を運ぶため、酸素と酸素を運ぶため、'`
- sample_t0.7: `'アルカリ性の薬剤を使用しています。  安全安心な製品ですので、安心してご利用いただけます。 様々な用途にご利用いただけます。 ＜成分＞アルカリ性・アルカリ性・アルカリ性・アルカリ性・アルカリ性・アルカリ性・アルカリ性・アルカリ性・アルカリ性・アルカリ性・アルカリ性・アルカリ性・アルカリ性・アルカリ性・アルカリ性・アルカリ性・'`

## en_know_science (knowledge)
**prompt:** `'The largest planet in the solar system is'`

- greedy: `' the Sun. The Sun is the largest planet in the solar system, and the Sun is the largest in the solar system. The Sun is the largest in the solar system, and the Sun is the largest in the solar system. The Sun is the largest in the solar system, and the Sun is the largest in the solar system. The Sun is the largest in the solar system, and the Sun is the largest in the solar system. The Sun is the largest in the solar'`
- sample_t0.7: `' called the HiO2. The HiO2 is about 166 million kilometers (155 million miles) away and 75 million kilometers (42 million miles) away. The HiO2 is about 150 million kilometers (100 million miles) away. The HiO2 is about 120 million kilometers (24 million miles) away, and the HiO2 is'`

## en_know_author (knowledge)
**prompt:** `'Romeo and Juliet was written by'`

- greedy: `' the same author. The book was published in 1992. The book was published in 2000 by the same author. The book was published in 2001 by the same author. The book was published in 2002 by the same author. The book was published in 2003 by the same author. The book was published in 2004 by the same author. The book was published in '`
- sample_t0.7: `' Paula Cuenca, who had originally been working for her mother, and that she had been working for her husband. Cuenca also wrote her own memoirs. When Cuenca was working for the University of Oxford, she was working for the University of Oxford and she began to write about her experiences. After the University of Oxford was founded, Cuenca and Juliet had a short but important relationship, and they had a love for'`

## ja_completion_daily (ja_completion)
**prompt:** `'朝起きてカーテンを開けると、外は一面の雪だった。'`

- greedy: `'そして、その雪は、雪の結晶が、雪の結晶が、雪の結晶が、雪の結晶が、雪の結晶が、雪の結晶が、雪の結晶が、雪の結晶が、雪の結晶が、雪の結晶が、雪の結晶が、雪の結晶が、雪の結晶が、雪の結晶が、雪の結晶が、雪の結晶が、雪の結晶が、雪の結晶が、'`
- sample_t0.7: `' 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、 雪は、'`

## en_completion_daily (en_completion)
**prompt:** `'When I opened the door this morning, I found'`

- greedy: `' the first of the three children, who had been in the house for a month. I had been in the house for a month, and I had been in the house for a month. I had been in the house for a month, and I had been in the house for a month. I had been in the house for a month, and I had been in the house for a month. I had been in the house for a month, and I had been in the'`
- sample_t0.7: `' myself wrapped in a brown, light brown or pinkish skin. I immediately started to think about this. It was a fancy white skin, and I had the possibility to come across myself. I remembered that I was having a lot of trouble with the Face Factory, and I had to wait until the Face Factory was ready. I took my hands off of the Face Factory, and I was very impressed'`

## code_py_max (code)
**prompt:** `'def find_max(numbers):\n    """Return the largest number in the list."""\n'`

- greedy: `'    """Return the largest number in the list""\n    ""Return the largest number in the list""\n    ""Return the largest number in the list""\n    ""Return the largest number in the list""\n    ""Return the largest number in the list""\n    ""Return the largest number in the list""\n    ""Return the largest number in the list""\n    ""Ret'`
- sample_t0.7: `'    """Return the largest number in the list."""\n    """Return the largest number in the list."""\n    """Return the largest number in the list."""\n    """Return the largest number in the list."""\n    """Return the largest number in the list."""\n    """Return the largest number in the list."""\n    """Return'`

## code_py_reverse (code)
**prompt:** `'# 文字列を逆順にする関数\ndef reverse_string(s):\n'`

- greedy: `'def 変数\ndef 変数\ndef 変数\ndef 変数\ndef 変数\ndef 変数\ndef 変数\ndef 変数\ndef 変数\ndef 変数\ndef 変数\ndef 変数\ndef 変数\ndef 変数\ndef 変数\ndef 変数\ndef 変数\ndef 変数\ndef 変数\ndef'`
- sample_t0.7: `'print("");\nprint("");\nprint("");\nprint("");\nprint("");\nprint("");\nprint("");\nprint("");\nprint("");\nprint("");\nprint("");\nprint("");\nprint("");\nprint("");\nprint("");\nprint("");\n'`

