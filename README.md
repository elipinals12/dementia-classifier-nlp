# Dementia Classifier (NLP)

Classifying whether a short spoken picture description came from someone with dementia, using only the transcript. Four model families, five text representations, 100 held-out transcripts.

Best model: a 4-layer feed-forward net on multinomial bag-of-words, **86% accuracy, 0.87 F1**.

## Task

Participants describe the "Cookie Theft" picture, a standard cognitive-assessment prompt. Each transcript is labeled `dementia` or `control`.

| Split | Transcripts | Dementia | Control |
|---|---|---|---|
| Train | 398 | 51% | 49% |
| Test | 100 | 53% | 47% |

Two short anonymous excerpts:

> **Control:** "well for one thing this boy's on the stool getting cookies . and his stool's about to fall . [...] the mother's drying dishes and water's running over ."

> **Dementia:** "well why why they must they they must have put put something in the in the in something over here . [...] you gotta get the the thing out of the out of the yeah ? I guess so"

## Results

Best configuration of each model, on the test set:

| Model | Features | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|
| Feed-forward net (4-layer, PyTorch) | Multinomial BoW | 0.87 | 0.87 | 0.87 | 0.86 |
| SVM (gradient descent, from scratch) | Binary BoW | 0.85 | 0.85 | 0.85 | 0.84 |
| Logistic regression (scikit-learn) | Multinomial BoW / TF-IDF | 0.86 | 0.81 | 0.83 | 0.83 |
| Frozen BERT + 4-layer classifier (Keras) | [CLS] embedding | 0.79 | 0.79 | 0.79 | 0.78 |

Simple word counts beat learned embeddings throughout. CBOW and skip-gram were trained from scratch on 398 short transcripts and stayed much weaker.

![Test accuracy per epoch](images/nn_test_accuracy.png)

Caveats: the test set is small (one transcript = one point), and configurations were compared on that same test set, so treat the numbers as optimistic. This is a class project, not a diagnostic tool.

## Files

| File | What |
|---|---|
| `main.ipynb` | overview, all models in one place |
| `data/data_processing.ipynb` | builds the five feature sets |
| `logistic_regression.ipynb`, `SVM.ipynb`, `nn.ipynb`, `BERT.ipynb` | one per model |
| `LLM.ipynb` | unfinished few-shot LLM experiment |
| `utils.py` | metrics and charts |

## Data

**Not included.** The transcripts come from [DementiaBank](https://dementia.talkbank.org/), which controls access to participant data. The full transcripts, features derived from them, and notebook outputs that quoted them were removed from this repo. With your own access, load the transcripts in `data/data_processing.ipynb` (columns `input`, `output`) and run it from inside `data/` to rebuild the feature files the other notebooks read. The notebook's original Hugging Face source is no longer available.

## Team

Ryan Tietjen, Eli Pinals, Rebecca Lee, Weijia Xiao. Northeastern University, NLP final project, Fall 2024.
