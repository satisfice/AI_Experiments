py laj_evaluate.py experiments\allergies.json --trials 10 --temperature 0.0 --cycle
py laj_evaluate.py experiments\allergies.json --trials 10 --temperature 0.4 --cycle
py laj_evaluate.py experiments\allergies.json --trials 10 --temperature 0.8 --cycle
py laj_evaluate.py experiments\allergies.json --trials 10 --temperature 0.0 --cycle --model gemma3:12b
py laj_evaluate.py experiments\allergies.json --trials 10 --temperature 0.4 --cycle --model gemma3:12b
py laj_evaluate.py experiments\allergies.json --trials 10 --temperature 0.8 --cycle --model gemma3:12b
py laj_evaluate.py experiments\allergies.json --trials 10 --temperature 0.0 --cycle --model deepseek-r1:8b
py laj_evaluate.py experiments\allergies.json --trials 10 --temperature 0.4 --cycle --model deepseek-r1:8b
py laj_evaluate.py experiments\allergies.json --trials 10 --temperature 0.8 --cycle --model deepseek-r1:8b

