# CareerAI Architecture and Technical Specifications

This document outlines the architectural design, software components, and UML diagrams for **CareerAI**, a hybrid knowledge-graph and deep-learning career recommendation system.

---

## 1. High-Level System Architecture

CareerAI integrates an O*NET-derived Knowledge Graph, trained neural recommendation models (GCN + GMF), a RAG document-retrieval module, an LLM explanation engine with hallucination filtering, and an interactive Streamlit UI.

```mermaid
flowchart TB
    subgraph UI["Streamlit User Interface (app.py)"]
        Upload["Resume Upload\n(PDF / DOCX / TXT)"]
        Manual["Manual Skill Entry\n& Normalisation"]
        Controls["Hyperparameter Sliders\n(α, β, w_demand, Hours/Wk)"]
        Dashboard["Top-3 Career Matches &\nFused Score Visualisation"]
        GapUI["Skill Gap Table &\n5-Phase Roadmap"]
        PDF["PDF Report Exporter\n(report_pdf.py)"]
    end

    subgraph KG["Knowledge Graph Engine (kg.py)"]
        Edges["data/kg_edges.csv\n(8,145 Triplets)"]
        Occs["data/occupations.csv\n(24 IT Careers)"]
        Alias["Skill Normaliser &\nConcept Hierarchy"]
        DemandWeights["data/india_demand_weights.csv\n(Skill Demand Frequencies)"]
        GraphOps["IDF Weights, Graph Affinity\n& Subgraph Generator"]
    end

    subgraph Models["Hybrid Recommender Layer (recommender.py)"]
        GCN["Graph Convolutional Network\n(models/gcn_model.py)"]
        GMF["Generalised Matrix Factorisation\n(models/gmf_model.py)"]
        Fusion["Score Fusion:\nScore = α·GCN + (1-α)·GMF"]
        FallbackRec["Baseline Recommender Fallback\n(Cosine Sim + Manual Prior)"]
    end

    subgraph RAG["Retrieval-Augmented Generation (rag.py)"]
        Postings["data/job_postings.csv\n(Market Postings Corpus)"]
        Descriptions["data/job_descriptions/\n(Imported .txt JDs)"]
        TFIDF["TF-IDF Vector Index\n(Offline, Instant)"]
        Chroma["ChromaDB Vector Store\n(MiniLM Embeddings)"]
    end

    subgraph Planning["Gap Analysis & Roadmapping (services_gap.py)"]
        GapTable["Skill Gap Matrix\n(Status: Possessed / Unknown / Missing)"]
        PriorityRank["Priority Bands\n(High, Medium, Low)"]
        RoadmapGen["5-Phase Learning Roadmap\n(Time-scaled to Study Hours)"]
    end

    subgraph LLM["LLM Grounding & Explanations (llm.py)"]
        PromptBuilder["Grounding Prompt Builder\n(Strict KG & Evidence Delimited)"]
        Providers["LLM Providers:\nOllama | Gemini | Claude | Offline"]
        EvidenceFilter["Action Step Evidence Filter\n(Deterministic Fallback on Hallucination)"]
    end

    %% Data Connections
    Upload -->|Raw Document| Alias
    Manual -->|User Skills| Alias
    Edges --> GraphOps
    Occs --> GraphOps
    DemandWeights --> GraphOps

    Alias -->|Student Vector| Fusion
    GraphOps -->|Graph Data| GCN
    Alias -->|Skill Vector| GMF
    GCN --> Fusion
    GMF --> Fusion
    Fusion -.->|Checkpoint Failure| FallbackRec

    Fusion --> Dashboard
    Alias --> GapTable
    GraphOps --> GapTable
    GapTable --> PriorityRank --> RoadmapGen --> GapUI

    Postings --> TFIDF
    Descriptions --> Chroma
    TFIDF -->|Retrieved Evidence| PromptBuilder
    Chroma -->|Retrieved Evidence| PromptBuilder

    GapTable --> PromptBuilder
    PromptBuilder --> Providers --> EvidenceFilter --> Dashboard
    Dashboard --> PDF
```

---

## 2. UML Use-Case Diagram

```mermaid
graph LR
    User((Student / Job Seeker))
    Admin((Evaluator / Developer))
    ExtLLM((External LLM API))

    subgraph CareerAI System
        UC1[Upload Resume]
        UC2[Enter Skills Manually]
        UC3[Inspect Resolved KG Skills]
        UC4[Compute Fused Career Recommendations]
        UC5[Adjust Fusion α & Demand β Sliders]
        UC6[View Core-Stack Gap Analysis]
        UC7[Explore 5-Phase Learning Roadmap]
        UC8[View Grounded AI Explanation & Evidence]
        UC9[Download Comprehensive PDF Report]
        UC10[Train GCN & GMF Models]
        UC11[Run Offline Recommendation & Retrieval Evaluation]
        UC12[Run Self-Test & Pytest Suites]
    end

    User --> UC1
    User --> UC2
    User --> UC3
    User --> UC4
    User --> UC5
    User --> UC6
    User --> UC7
    User --> UC8
    User --> UC9

    UC8 -.->|Optional API Call| ExtLLM

    Admin --> UC10
    Admin --> UC11
    Admin --> UC12
```

---

## 3. UML Class Diagram

```mermaid
classDiagram
    class KnowledgeGraph {
        +dict occupations
        +dict technologies
        +dict skills
        +dict knowledge
        +dict idf
        +dict demand_weights
        +str demand_source
        +float beta
        +resolve_skills(tokens: list) dict
        +student_vector(resolved: dict) dict
        +career_weight(occ: str, key: str, beta: float) float
        +career_profile(occ: str, beta: float) dict
        +skill_gap(occ: str, svec: dict, n: int) list
        +matched_entities(occ: str, svec: dict) list
        +core_stack(occ: str, n: int) list
        +subgraph_dot(user: str, matched: list, career: str, gap: list) str
    }

    class GCNModel {
        +int hidden_dim
        +int out_dim
        +float dropout
        +forward() Tensor
        +score_students(graph_data, svec) Tensor
    }

    class GMFModel {
        +int n_ents
        +int n_occs
        +int emb_dim
        +Embedding skill_emb
        +Embedding occ_emb
        +forward(skill_idxs, occ_idxs) Tensor
        +score_batch_students(skill_mat) Tensor
    }

    class RecommenderModule {
        <<module>>
        +_load_fused_models() dict
        +rank_careers_fused(svec, top_k, alpha, w_demand, beta) list
        +rank_careers(svec, top_k, w_demand, beta) list
    }

    class JobIndex {
        +str backend
        +DataFrame df
        +TfidfVectorizer _vec
        +ndarray matrix
        +search(query: str, top_k: int) list
    }

    class ChromaIndex {
        +str backend
        +Collection _col
        +SentenceTransformer _model
        +search(query: str, top_k: int) list
    }

    class ServicesGapModule {
        <<module>>
        +skill_gap_table(career, svec, kg, explicit_skills, n_rows) list
        +learning_roadmap(career, gap_rows, hours_per_week) list
    }

    class LLMModule {
        <<module>>
        +build_prompt(...) str
        +generate_explanation(...) tuple
        +filter_unsupported_action_steps(...) str
        +offline_explanation(...) str
    }

    class ResumeParserModule {
        <<module>>
        +extract_text(file, filename) str
        +extract_skills(text) list
        +parse_resume(text) dict
    }

    KnowledgeGraph <.. RecommenderModule : consumes
    KnowledgeGraph <.. ServicesGapModule : consumes
    GCNModel <.. RecommenderModule : evaluates
    GMFModel <.. RecommenderModule : evaluates
    JobIndex <.. RAGModule : provides
    ChromaIndex <.. RAGModule : provides
    ServicesGapModule <.. LLMModule : verifies grounding
    ResumeParserModule <.. UI : input profile
```

---

## 4. UML Sequence Diagram: End-to-End Recommendation

```mermaid
sequenceDiagram
    autonumber
    actor Student as Student
    participant UI as Streamlit UI (app.py)
    participant Parser as ResumeParser (resume_parser.py)
    participant KG as KnowledgeGraph (kg.py)
    participant Rec as Recommender (recommender.py)
    participant Gap as ServicesGap (services_gap.py)
    participant RAG as RAGModule (rag.py)
    participant LLM as LLMModule (llm.py)

    Student->>UI: Upload resume (e.g., sample_resume_ml.pdf)
    UI->>Parser: extract_text(uploaded_file)
    Parser-->>UI: raw_text
    UI->>Parser: parse_resume(raw_text)
    Parser-->>UI: {name, gpa, experience_years, skills}
    UI->>KG: resolve_skills(skills)
    KG-->>UI: {direct, concept, unknown}
    UI->>Student: Display parsed skills & KG mapping

    Student->>UI: Click "Recommend careers"
    UI->>KG: student_vector(resolved)
    KG-->>UI: student_vector
    UI->>Rec: rank_careers_fused(svec, top_k=3, alpha, beta, w_demand)
    Rec->>Rec: Compute GCN cosine sim + GMF dot product
    Rec-->>UI: ranked_careers (scores, metrics, metadata)

    loop For Top-3 Careers
        UI->>KG: matched_entities(career, svec)
        KG-->>UI: matched_list
        UI->>KG: skill_gap(career, svec)
        KG-->>UI: gap_list
        UI->>Gap: skill_gap_table(career, svec, kg, explicit_skills)
        Gap-->>UI: gap_table (Status, Priority, Recommended action)
        UI->>Gap: learning_roadmap(career, gap_table, hours_per_week)
        Gap-->>UI: 5-phase roadmap
        UI->>RAG: retrieve_for_career(career, matched, gap)
        RAG-->>UI: retrieved_postings
        UI->>LLM: generate_explanation(profile, career, info, evidence, gap_table)
        LLM->>LLM: filter_unsupported_action_steps()
        LLM-->>UI: (grounded_explanation, source_label)
        UI->>KG: subgraph_dot(student, matched, career, gap)
        KG-->>UI: graphviz_dot_source
    end

    UI->>Student: Render Top-3 Cards, Gap Tables, Roadmap, Subgraphs & PDF Download Button
```
