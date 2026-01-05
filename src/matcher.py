from sklearn.metrics.pairwise import cosine_similarity

def compute_similarity(resume_emb, jd_emb):
    return float(cosine_similarity([resume_emb], [jd_emb])[0][0])

def rank_jobs(resume_emb, job_embeddings, job_titles):
    scores = [compute_similarity(resume_emb, e) for e in job_embeddings]
    ranked = sorted(zip(job_titles, scores), key=lambda x: x[1], reverse=True)
    return ranked
