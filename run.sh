#!/bin/bash

while true
do
    clear
    echo "🤖 DucGPT Auto Recovery"
    echo "Started: $(date)"

    echo ""

    python3 DucGPT/main.py

    EXIT_CODE=$?

    if [ $EXIT_CODE -eq 0 ]; then
        echo ""
        echo "✅ Finished one dataset piece."
        echo "➡️ Starting the next piece in 5 seconds..."
        sleep 5
        continue
    fi

    echo ""
    echo "💀 DucGPT crashed."
    echo "🔄 Restarting in a minute..."
    sleep 60
done