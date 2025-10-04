#!/bin/bash

# VoiceSearch - Push to GitHub Script
# Usage: ./push_to_github.sh

echo "=========================================="
echo "VoiceSearch - Push to GitHub"
echo "=========================================="
echo ""

# Check if we're in the right directory
if [ ! -f "main.py" ]; then
    echo "Error: Please run this script from the VoiceSearch directory"
    exit 1
fi

# Prompt for GitHub credentials
echo "Please enter your GitHub credentials:"
echo ""
read -p "GitHub username (r90941022): " GITHUB_USER
GITHUB_USER=${GITHUB_USER:-r90941022}

echo ""
echo "You need a Personal Access Token (not your GitHub password)"
echo "Create one at: https://github.com/settings/tokens"
echo "Required permissions: 'repo'"
echo ""
read -sp "GitHub Personal Access Token: " GITHUB_TOKEN
echo ""

if [ -z "$GITHUB_TOKEN" ]; then
    echo "Error: Token cannot be empty"
    exit 1
fi

echo ""
echo "Pushing to GitHub..."
echo ""

# Push using credentials
git push https://${GITHUB_USER}:${GITHUB_TOKEN}@github.com/r90941022/VoiceSearch.git main

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✅ Successfully pushed to GitHub!"
    echo "=========================================="
    echo ""
    echo "View your repository at:"
    echo "https://github.com/r90941022/VoiceSearch"
    echo ""
else
    echo ""
    echo "❌ Push failed. Please check your token and try again."
    exit 1
fi
