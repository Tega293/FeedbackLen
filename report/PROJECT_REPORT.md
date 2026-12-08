# FeedbackLens project report

> Fill each bracket with your own work and measured results. Do not present placeholders or example numbers as findings.

## Title page
**FeedbackLens: Customer Feedback Analyzer**  
Student(s): [names]  
Institution/course: [course]  
Date: [date]

## 1. Introduction
Explain why businesses need to summarize customer feedback. State the problem, project aim, and objectives: predict sentiment, classify topic, surface keywords, and present review patterns in a web app.

## 2. Background and related work
Explain sentiment analysis, text classification, TF-IDF, Logistic Regression, Linear SVM, and evaluation metrics in your own words. Cite the papers, books, or official documentation you actually read.

## 3. Data
- Public dataset and source: [name, URL/citation, license/terms]
- Local business and review source: [describe without exposing private information]
- Number of reviews: [counts]
- Collection dates and selection method: [details]
- Label definitions and labeling process: [details]
- Sentiment and topic counts: [table]
- Privacy steps: [steps]

## 4. Methodology
Describe cleaning, tokenization, stop-word handling, Pidgin normalization, TF-IDF settings, train/test split, class imbalance handling, Logistic Regression/Linear SVM, optional DistilBERT fine-tuning, and how topic and sentiment predictions are made. Explain why any departure from the project brief was necessary.

## 5. System design and implementation
Describe the Python pipeline, CSV validation, React and Tailwind CSS interface, FastAPI endpoints, charts, keyword extraction, editable reply drafts, account sessions, SQLite history, and CSV download. Add an architecture diagram and screenshots from your own working app.

## 6. Results
Report actual accuracy, macro precision, macro recall and macro F1 for both sentiment models. Include a confusion matrix, topic-classification results, runtime for 1,000 rows, and the exact test-set size. State whether the targets were met. Do not tune on the final local test set.

## 7. Error analysis and discussion
Review examples the model got wrong (remove identifying details). Discuss sarcasm, short reviews, ambiguous topics, class imbalance, Pidgin/code-mixing, and dataset limitations. Explain what the errors show.

## 8. Conclusion and future work
Summarize what was built and learned. Suggest improvements such as broader local-language preprocessing, stronger labels, more transformer experiments, account recovery, or deployment improvements.

## References
[List sources in the citation format required by your course.]

## Appendix
Add setup instructions, label guide, extra metrics, and demo screenshots.
