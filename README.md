# Spam Message Detector (Text Classification)

Classify SMS messages as spam or not spam (ham) with basic natural language processing: text cleaning, TF-IDF features, and a comparison of Multinomial Naive Bayes with Logistic Regression.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/littlepasluv/spam-message-detector/blob/main/spam_message_detector.ipynb)

> **If the badge does not open:** check that the repository is named `spam-message-detector`, that it is public, and that your default branch is `main`. The notebook reads `sms_messages.csv` from the same repository when it runs in Colab.

## Dataset source

`sms_messages.csv` — the practice SMS dataset supplied by **VirtualWorks** in the Task 2 project files of the AI & Machine Learning internship. It holds 5,520 messages labelled `ham` (4,730) or `spam` (790). The messages were written by VirtualWorks for practice: phone numbers start with `01234` and links end in `.example`, so none of them is real.

## What is included

- `spam_message_detector.ipynb` — the complete, executed notebook with printed outputs and charts.
- `sms_messages.csv` — the dataset.
- `requirements.txt` — the Python packages needed to run the notebook locally.

## How to run

**Google Colab:** click the **Open In Colab** badge above, then choose **Runtime → Run all**.

**Locally:**

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook spam_message_detector.ipynb
```

Keep `sms_messages.csv` in the same folder as the notebook and run all cells from top to bottom.

## Method

1. **Clean:** lowercase, remove punctuation, collapse repeated spaces. The most common words per class are listed and plotted.
2. **Remove duplicates:** 2,947 messages are repeated copies. They are removed before splitting, leaving 2,573 unique messages (1,862 ham, 711 spam), so the same message can never be in both the training and the test set.
3. **Split:** 80% training (2,058) and 20% test (515: 373 ham, 142 spam), stratified by label, `random_state=42`.
4. **Features:** `TfidfVectorizer`, **fitted on the training messages only**; the test messages are only transformed.
5. **Models:** `MultinomialNB()` and `LogisticRegression(max_iter=1000)`.
6. **`predict(message)`:** cleans a new message, transforms it with the fitted vectorizer, and returns the label and spam probability.

## Why accuracy alone is misleading

Most messages are ham. A model that answers "ham" for everything scores **72.43% accuracy** on the test set while catching **0% of the spam** (it would score about 86% on the original data, where only 14% is spam). A high accuracy can therefore hide a detector that does nothing. Precision, recall and F1 for the spam class show what matters: how many flagged messages really are spam, and how much spam is caught.

## Results (test set, spam class)

| Model | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|
| Always-ham baseline | 0.00% | 0.00% | 0.00% | 72.43% |
| Multinomial Naive Bayes | 100.00% | 90.14% | 94.81% | 97.28% |
| **Logistic Regression** | **100.00%** | **93.66%** | **96.73%** | **98.25%** |

Confusion matrices (rows are actual, columns are predicted):

| Naive Bayes | Pred. ham | Pred. spam |   | Logistic Regression | Pred. ham | Pred. spam |
|---|---:|---:|---|---|---:|---:|
| Actual ham | 373 | 0 |   | Actual ham | 373 | 0 |
| Actual spam | 14 | 128 |   | Actual spam | 9 | 133 |

## Error examples

Logistic Regression gets 9 of the 515 test messages wrong. All 9 are spam predicted as ham. Five of them:

| # | Message | Actual | Predicted | Spam probability | Why |
|---|---|---|---|---:|---|
| 1 | Your cab is arriving in 3 minutes. Driver: Pooja. thx | spam | ham | 0.029 | Every training message with "cab" or "arriving" (70) is ham. The text reads like a normal ride update, so the label itself is probably wrong. |
| 2 | Can you send me the OS notes before on Sunday? | spam | ham | 0.031 | "notes" appears only in ham in training. The dataset also contains this exact text labelled ham, so no model can get both copies right. |
| 3 | thanks for the help today farah | spam | ham | 0.043 | "thanks", "help" and "today" are strong ham words and there is no link, offer or call to action. Looks like label noise. |
| 4 | Good morning! Have a nice day ok? | spam | ham | 0.135 | A greeting with no spam vocabulary. The model only sees words, and every word here is neutral or ham-like. |
| 5 | Sorry wrong number. By the way, do you invest in stocks? Hurry! | spam | ham | 0.271 | A genuine miss: an investment scam written like a chat. Training has only one example of it, so "stocks" and "invest" are barely learned as spam words. |

**Pattern:** a bag-of-words model catches spam that uses spam words (free, claim, click, offer). It misses spam written like a normal conversation, and it cannot fix messages whose label is wrong.

## My own test messages

Written for this project; they contain no real phone numbers and no one else's messages.

| Message | Prediction | Spam probability |
|---|---|---:|
| Hey, are we still meeting for lunch at 1 pm tomorrow? | ham | 0.136 |
| Congratulations! You have won a free laptop. Claim your prize now at http://prize-claim.example | spam | 0.945 |
| Your OTP for login is 482913. Do not share it with anyone. | ham | 0.031 |

## Conclusion

I would choose **Logistic Regression**. Both models have 100% spam precision on the test set, but Logistic Regression catches more spam (recall 93.66% against 90.14%) and so has the higher F1 (96.73% against 94.81%). The scores come from one 515-message test set, and the remaining mistakes are spam written like ordinary chat plus a few messages whose labels look wrong, so they are not a guarantee on new messages.
