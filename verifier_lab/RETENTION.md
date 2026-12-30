# Exploratory retention experiment

2026-12-26 15:31:09.964708-05:00

See replay_protocol.md. A row appears after evaluation is complete for at least one seed. The first NatLang scores were used to design this follow-up. The 635 extra templated cases were held out of the earlier comparison.

|Training|Seeds|NatLang accuracy|NatLang rule F1|Relation accuracy|Relation valid|Attribute accuracy|Attribute valid|
|---|---:|---:|---:|---:|---:|---:|---:|
|Gold supervision|3|88.1|91.5|17.3|38.8|72.1|83.8|
|NatLang repetition|3|87.9|91.4|16.0|37.7|75.0|85.4|
|Format replay|3|87.4|89.8|83.5|91.0|96.6|98.0|
|Verdict|3|62.0|72.9|92.6|96.7|94.1|97.4|
|Balanced disagreement|3|61.8|73.6|93.1|96.9|94.7|97.6|

Format replay minus NatLang repetition on relations is +67.46 points. The paired 95% interval is [+62.68, +72.13]. Seed differences are +72.01, +64.16, +66.21.
