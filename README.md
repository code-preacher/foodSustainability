# Sustainable Farming Practices Decision Support System

A Flask web app that predicts wheat yield from crop data.

## Features

- Yield prediction with a random forest regressor
- Yield class (Low, Medium or High) with a random forest classifier
- Train the models on demand from the web page

## Built with

- Python
- Flask
- scikit-learn
- pandas

## Getting started

1. Install Python 3.
2. Clone the repository and install the packages:

   ```bash
   git clone https://github.com/code-preacher/foodSustainability.git
   cd foodSustainability
   pip install -r requirements.txt
   ```
3. Run it:

   ```bash
   python app.py
   ```
4. Open `http://localhost:5000`.

## Project structure

| Folder | Contents |
| --- | --- |
| `data/` | Dataset |
| `templates/` | HTML templates |

## Notes

- The model uses only the wheat rows in `data/crop_yield.csv`.
- Train the models before asking for a prediction.
