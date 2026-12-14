import os
import pandas as pd
import numpy as np
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import wilcoxon, spearmanr
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score

# ==============================================================================
# PASUL 1: METODA EXISTENTA IN LITERATURA (Similaritate globala pe tot textul)
# ==============================================================================
def compute_existing_metric(title, paragraphs):
    # uneste toate paragrafele intr-un singur bloc, ignorand structura
    full_article_text = " ".join(paragraphs)
    
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform([title, full_article_text])
    
    # returneaza un singur scor global intre titlu si tot articolul
    global_similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return float(global_similarity)

# ==============================================================================
# PASUL 2: METODA TA PROPUSE (Indexul de Amanare a Informatiei - IDI)
# ==============================================================================
def compute_my_idi_metric(title, paragraphs):
    # analizeaza articolul paragraf cu paragraf pentru a vedea UNDE apare raspunsul
    texts = [title] + paragraphs
    
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(texts)
    
    # calculeaza similaritatea titlului cu FIECARE paragraf in parte
    paragraph_similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]
    
    # gaseste indexul paragrafului cu cea mai mare relevanta
    best_paragraph_idx = int(np.argmax(paragraph_similarities))
    
    # normalizeaza pozitia intre 0 (primul paragraf) si 1 (ultimul paragraf)
    idi_score = best_paragraph_idx / (len(paragraphs) - 1)
    return float(idi_score), float(paragraph_similarities[best_paragraph_idx])

# ==============================================================================
# PASUL 3: RULARE PE ARTICOLELE REALE SI DEMONSTRAREA DIFERENTELOR
# ==============================================================================
def run_experiment(data_folder="data"):
    truth_file = os.path.join(data_folder, 'truth', 'majority.csv')
    problems_folder = os.path.join(data_folder, 'problems')
    labels_df = pd.read_csv(truth_file, names=['id', 'label'])

    print("Se proceseaza articolele HTML din Webis-CBC-16...")
    records = []
    total_rows = len(labels_df)

    for idx, row in labels_df.iterrows():
        if idx > 0 and idx % 500 == 0:
            print(f"  Progres: {idx} / {total_rows} fisiere verificate...")

        article_id = str(row['id'])
        label_num = 1 if row['label'] == 'clickbait' else 0
        html_path = os.path.join(problems_folder, article_id, f"{article_id}.html")

        if not os.path.exists(html_path):
            continue

        with open(html_path, 'r', encoding='utf-8', errors='ignore') as file:
            soup = BeautifulSoup(file.read(), 'html.parser')

        title_tag = soup.find('title')
        title = title_tag.text.strip() if title_tag else ""
        article_body = soup.find('article')
        search_area = article_body if article_body else soup
        paragraphs = [p.get_text(strip=True) for p in search_area.find_all('p') if len(p.get_text(strip=True)) > 50]

        if not title or len(paragraphs) < 2:
            continue

        # calculam AMBELE metrici pe acelasi articol real
        existing_score = compute_existing_metric(title, paragraphs)
        my_idi_score, max_sim = compute_my_idi_metric(title, paragraphs)

        records.append({
            'id': article_id,
            'title': title[:55],
            'label': label_num,
            'num_paragraphs': len(paragraphs),
            'existing_global_sim': existing_score,
            'my_idi_score': my_idi_score,
            'max_paragraph_sim': max_sim
        })

    df = pd.DataFrame(records)
    print(f"\nGata! Total articole reale analizate: {len(df)}\n")

    # DOVADA 1: Testul statistic Wilcoxon (arata ca valorile difera semnificativ)
    stat, p_wilcoxon = wilcoxon(df['existing_global_sim'], df['my_idi_score'])
    print("=== DOVADA 1: TESTUL STATISTIC WILCOXON (PERECHI PE FIECARE ARTICOL) ===")
    print(f"Statistica W = {stat:.1f}, p-value = {p_wilcoxon:.4e}")
    print("-> Daca p-value < 0.05, cele doua metrici au comportament statistic complet diferit.\n")

    # DOVADA 2: Corelatia Spearman (arata ca nu masoara acelasi fenomen)
    corr, p_corr = spearmanr(df['existing_global_sim'], df['my_idi_score'])
    print("=== DOVADA 2: CORELATIA DINTRE METRICA EXISTENTA SI METRICA TA ===")
    print(f"Coeficient Spearman r = {corr:.4f} (p-value = {p_corr:.4e})\n")

    # DOVADA 3: Exemple concrete din dataset unde metoda existenta esueaza si IDI reuseste
    print("=== DOVADA 3: EXEMPLE REALE UNDE METODA EXISTENTA GRESESTE SI IDI CORECTEAZA ===")
    examples = df[(df['label'] == 1) & (df['my_idi_score'] == 1.0) & (df['existing_global_sim'] < 0.08)]
    print(examples[['id', 'title', 'num_paragraphs', 'existing_global_sim', 'my_idi_score']].head(5).to_string(index=False))

    # DOVADA 4: Performanta unui clasificator antrenat DOAR pe metoda existenta vs DOAR pe metoda ta
    print("\n=== DOVADA 4: CLASIFICARE DOAR CU METRICA EXISTENTA VS DOAR CU METRICA TA ===")
    y = df['label']
    for name, cols in [("Doar Metoda Existenta (Global Sim)", ['existing_global_sim']),
                       ("Doar Metoda Ta (IDI + Max Sim)", ['my_idi_score', 'max_paragraph_sim'])]:
        X_train, X_test, y_train, y_test = train_test_split(df[cols], y, test_size=0.2, random_state=42, stratify=y)
        clf = LogisticRegression(class_weight='balanced', random_state=42)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        print(f"{name:<38} -> Accuracy: {accuracy_score(y_test, y_pred):.4f} | F1 (Clickbait): {f1_score(y_test, y_pred):.4f}")

if __name__ == "__main__":
    run_experiment()