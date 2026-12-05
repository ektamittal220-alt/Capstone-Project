## Triage - 
Accuracy is 0.76 for both prompts , but th evalid output drop from 24 to 17 . 
`zero shot ` | precision | 1.0 . For every class . 
The error are all unvalid outputs , not the wrong labels .
`Few shots ` addes new erors . food_quality precision dropped to 0.5625 , with 5 wrong item and 2 delievry delay  , tickets labelled food quality .
Show : Mechanism only , not how the Real model behaves .

## Retrieval index  - 
Every documnet fits inone chunk (longest is 142 character , chunk size 300) . So , spliiting only sepaarte conditons from rules . Embeddings from all-MiniLM-L6-v2 have 384 dimensions and unit length,Chroma's cosine distances matched 1 − cosine similarity. These checks confirm that the index is built consistently, so the similarity threshold of 0.25 is meaningful . 

## Retrieval Comparison -

