#!/bin/bash
# Download both datasets into data/raw/. Run from the project root:
#   bash scripts/download_data.sh
# Needs internet. If a compute node can't reach it, run on a login node.
# Home Credit needs: competition rules accepted on Kaggle + ~/.kaggle/kaggle.json (see SETUP.md)
set -e
mkdir -p data/raw
cd data/raw

# Taiwan (UCI)
if [ ! -f "default of credit card clients.xls" ]; then
    echo "Downloading Taiwan data..."
    curl -L -o taiwan.zip "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
    unzip -o taiwan.zip
    rm taiwan.zip
fi

# Home Credit (Kaggle) - the two files every notebook needs, then the three extra tables for the rich-input model
# (notebook 04 with INPUTS = "rich"; about 1 GB more in total)
for f in application_train.csv installments_payments.csv bureau.csv credit_card_balance.csv previous_application.csv; do
    if [ ! -f "$f" ]; then
        echo "Downloading $f..."
        kaggle competitions download -c home-credit-default-risk -f "$f" -p .
        # Kaggle sometimes zips single files, sometimes not
        if [ -f "$f.zip" ]; then unzip -o "$f.zip" && rm "$f.zip"; fi
    fi
done

echo "data/raw now has:"
ls -lh
