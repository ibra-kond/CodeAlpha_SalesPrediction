# LinkedIn material

## Post

How should a marketing team share its budget between TV, radio and newspapers? I built a tool that suggests an answer, and says how far to trust it, for my Data Science internship at @CodeAlpha.

I compared 11 approaches on 200 markets. On 40 markets the model had never seen, the average error is 0.526 thousand units, against 4.747 when always guessing the median.

What the data shows:
• TV goes with more sales when radio is high too
• TV brings less and less as its budget grows
• no measurable effect of newspapers here

What I want to be honest about:
• my 80% range covered only 70% of real sales, so it is too narrow
• these are associations, not proof of cause: the app recommends a geographic A/B test before moving any real budget

Built with scikit-learn, FastAPI and Streamlit, with tests and Docker files.

Code: https://github.com/ibra-kond/CodeAlpha_SalesPrediction

#CodeAlpha #DataScience #MachineLearning #Marketing

## Video script (about 2 min 30 s)

| Time | On screen | What to say |
|---|---|---|
| 0:00 - 0:20 | Application title | "You have an advertising budget. How much for TV, radio and newspapers? This is my CodeAlpha project." |
| 0:20 - 0:55 | Prediction tab: raise TV, then radio | "I enter the budgets. The app forecasts sales with an 80% range, and shows what one more unit of budget would bring on each channel." |
| 0:55 - 1:25 | Budget allocation section | "Here it shares the same total differently. It respects my limits, stays inside the data it knows, and shows the uncertainty of the gain." |
| 1:25 - 1:55 | Model & limits tab, comparison chart | "I compared eleven models with repeated cross-validation. The key was the interaction between TV and radio, plus a curve for diminishing returns." |
| 1:55 - 2:10 | Test predictions chart | "On 40 unseen markets, the average error is 0.53 thousand units, against 4.75 for a naive guess." |
| 2:10 - 2:30 | A/B test message, then limits | "The limit: this is association, not cause. Before moving a real budget, run a geographic A/B test. The code is on GitHub. Thank you!" |
