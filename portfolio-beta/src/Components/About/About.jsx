import "./About.css";
import { Fragment, useId, useState } from "react";
import { Link } from "react-router-dom";
import sail_logo from "../../assets/sail_logo.jpg";
import duke_logo from "../../assets/duke_logo.png";
import nvidia_logo from "../../assets/nvidia_logo.png";
import google_logo from "../../assets/google_logo.png";
import amd_logo from "../../assets/amd_logo.png";
import gpic_thumbnail from "../../assets/gpic.jpeg";

const orgLogos = {
  "Stanford Vision and Learning Lab (SVL)": { src: sail_logo, wide: false },
  "Advised by Dr. Lawrence Carin, Duke University": { src: duke_logo, wide: false },
  "aiMIND Study Group, Duke University": { src: duke_logo, wide: false },
  NVIDIA: { src: nvidia_logo, wide: false },
  Google: { src: google_logo, wide: false },
  "AMD (Advanced Micro Devices, Inc.)": { src: amd_logo, wide: true },
  "Duke University": { src: duke_logo, wide: false },
};

const highlights = [
  {
    label: "Focus",
    value: "Multimodal LLMs & visual generation",
  },
  {
    label: "Previously",
    value: "NVIDIA · Google · AMD · Stanford SVL",
  },
];

const experiences = [
  {
    id: "svl-researcher",
    group: "research",
    title: "Machine Learning Researcher",
    location: "Stanford, CA, USA",
    org: "Stanford Vision and Learning Lab (SVL)",
    dates: "Jan 2026 – Sep 2026",
    summary: "Visual Generation · GPIC (ICLR 2027) · Dataset",
    incoming: false,
    details: [
      "Developed a new visual generation dataset and benchmarked state-of-the-art image generation models.",
    ],
  },
  {
    id: "carin-researcher",
    group: "research",
    title: "Machine Learning Researcher",
    location: "Durham, NC, USA",
    org: "Advised by Dr. Lawrence Carin, Duke University",
    dates: "Jan 2025 – May 2025",
    summary: "Topic Modeling · Embeddings · Latent Factor Models",
    incoming: false,
    details: [
      "Developed a scalable Bag-of-Words topic model that learns interpretable low-dimensional document embeddings.",
      "Extended the model to integrate document-level question-answer data, designing a double-softmax latent factor model to identify narratives that explain structured QA responses across documents.",
    ],
  },
  {
    id: "aimind-researcher",
    group: "research",
    title: "Machine Learning Researcher",
    location: "Durham, NC, USA",
    org: "aiMIND Study Group, Duke University",
    dates: "Mar 2024 – May 2025",
    summary: "Multimodal DL · Retinal Imaging",
    incoming: false,
    details: [
      "Led the development of a multimodal deep learning model in PyTorch to predict neurodegenerative disease progression, and built scalable pipelines to process 6,000+ retinal images for end-to-end training.",
      "Achieved AUC of 0.985 on Mild Cognitive Impairment prediction with a fused multimodal EfficientNet-B6.",
    ],
  },
  {
    id: "nvidia-intern",
    group: "experience",
    title: "Software Engineering Intern",
    location: "Santa Clara, CA, USA",
    org: "NVIDIA",
    dates: "Sep 2026 – Dec 2026",
    summary: "Failure Triage · Log Clustering · CI Observability",
    incoming: false,
    details: [
      "Designed and productionized an end-to-end automated failure triage platform built to work across any QA team, accelerating regression triage, improving test pass rates, and saving 30–60 hrs/week of manual triage per team.",
      "Developed a failure log representation and clustering algorithm using IDF-weighted Tversky similarity with sparse binary vector multiplication, grouping 1,000 GPU test failures in 6.7s on a single CPU core with 0.95+ precision.",
      "Deployed an end-to-end observability platform to monitor live pipeline processes, latest database status, critical-path runtimes across GitLab job DAGs, and token usage for agent skills.",
    ],
  },
  {
    id: "google-intern",
    group: "experience",
    title: "Software Engineering Intern",
    location: "Sunnyvale, CA, USA",
    org: "Google",
    dates: "Jun 2026 – Sep 2026",
    summary: "Multi-Agent Systems · VertexAI · LLM-as-a-Judge",
    incoming: false,
    details: [
      "Designed and engineered a multi-agent postmortem generation pipeline end-to-end within the Google Cloud Networking team to automate data collection, analyze incidents, determine root cause, and reduce report drafting time from days to minutes, with adaptable features and Google-wide exposure for broader organization use.",
      "Implemented a scalable evaluation framework utilizing LLM-as-a-Judge with VertexAI and human-in-the-loop refinement to guarantee the technical accuracy and reliability of generated incident diagnostics.",
    ],
  },
  {
    id: "amd-intern",
    group: "experience",
    title: "Software Engineering Intern",
    location: "Austin, TX, USA",
    org: "AMD (Advanced Micro Devices, Inc.)",
    dates: "Jun 2025 – Sep 2025",
    summary: "Agentic RAG · FastMCP · MongoDB",
    incoming: false,
    details: [
      "Designed an agentic system using FastMCP and RAG to interface a production-ready LLM-powered assistant with internal triage tools, accelerating silicon log analysis and automated failure triage for next-generation server CPUs.",
      "Spearheaded the development of a LLM-powered debugging assistant that translates engineers' natural language requests into optimized MongoDB queries for efficient data retrieval and diagnostics.",
      "Established a self-hosted MongoDB sync pipeline from Cosmos DB using Python and GitHub Actions, achieving faster access latency, reduced API costs, and elimination of rate limiter failures through read/write optimization.",
    ],
  },
  {
    id: "duke-ta",
    group: "experience",
    title: "Teaching Assistant",
    location: "Durham, NC, USA",
    org: "Duke University",
    dates: "Fall 2024 – Spring 2025",
    summary: "Machine Learning",
    incoming: false,
    details: [
      "2025 Spring: ECE580 Introduction to Machine Learning (Graduate). Key concepts include discriminative/generative classifiers (SVM, RVM, logistic regression, Bayes), dimensionality reduction, feature selection, and performance evaluation.",
      "2024 Fall: ECE480 Applied Probability for Statistical Learning. Key concepts include Bayesian inference, probabilistic reasoning, mixture models, and model selection.",
      "2024 Fall: CS371 Elements of Machine Learning. Key concepts include linear/nonlinear SVM, kernels, decision trees, CNNs, and transformers.",
    ],
  },
];

const publications = [
  {
    title: "GPIC: A Giant Permissive Image Corpus for Visual Generation",
    venue: "ICLR 2027",
    thumbnail: gpic_thumbnail,
    abstract: (
      <>
        Studying scalable methods for visual generative modeling requires large,
        accessible, and stable datasets. We introduce <strong>GPIC</strong>, a
        Giant Permissive Image Corpus of approximately{" "}
        <strong>28 trillion pixels</strong>. GPIC comprises diverse internet
        images captioned by a state-of-the-art vision-language model, including
        100M training, 200K validation, and 1M test examples. Moreover, all GPIC
        images are permissively licensed for both research and commercial use.
        GPIC is safety-filtered, deduplicated, and centrally hosted on Hugging
        Face. We provide a benchmarking protocol for generative modeling on
        GPIC. Finally, we provide a reference baseline for pixel-space flow
        matching on GPIC.
      </>
    ),
    authors: [
      { name: "Keshigeyan Chandrasegaran", marks: "*,1" },
      { name: "Kyle Sargent", marks: "*,1" },
      { name: "Suchir Agarwal", marks: "1" },
      { name: "Michael Jang", marks: "1", highlight: true, breakAfter: true },
      { name: "Michael Poli", marks: "1,2" },
      { name: "Juan Carlos Niebles", marks: "1,4" },
      { name: "Justin Johnson", marks: "3" },
      { name: "Jiajun Wu", marks: "1" },
      { name: "Li Fei-Fei", marks: "1" },
    ],
    affiliations: [
      { mark: "1", name: "Stanford University" },
      { mark: "2", name: "Radical Numerics" },
      { mark: "3", name: "University of Michigan" },
      { mark: "4", name: "Salesforce Research" },
    ],
    note: "* Equal contribution",
    links: [
      { label: "Project Page", href: "https://gpic.stanford.edu/" },
      { label: "Paper", href: "https://arxiv.org/abs/2605.30341" },
      { label: "Dataset", href: "https://huggingface.co/datasets/stanford-vision-lab/gpic" },
      { label: "Code", href: "https://github.com/keshik6/gpic" },
    ],
  },
];

const PublicationCard = ({ publication }) => {
  const [showAbstract, setShowAbstract] = useState(false);
  const abstractId = useId();

  return (
    <article className="pub-card">
      <div className="pub-top">
        <Link
          className="pub-banner"
          to={publication.links[0].href}
          target="_blank"
          rel="noopener noreferrer"
          aria-label={`${publication.title} project page`}
        >
          <img src={publication.thumbnail} alt={publication.title} />
        </Link>
        <div className="pub-body">
          <div className="pub-meta-row">
            {publication.venue && (
              <span className="pub-venue">{publication.venue}</span>
            )}
            <span className="pub-note">{publication.note}</span>
          </div>
          <h3 className="pub-title">
            <Link to={publication.links[0].href} target="_blank" rel="noopener noreferrer">
              {publication.title}
            </Link>
          </h3>
          <p className="pub-authors">
            {publication.authors.map((author, i) => (
              <Fragment key={author.name}>
                <span className="pub-author">
                  <span className={author.highlight ? "pub-author-me" : undefined}>{author.name}</span>
                  <sup>{author.marks}</sup>
                </span>
                {i < publication.authors.length - 1 && (
                  <>
                    {author.breakAfter ? (
                      <>
                        {", "}
                        <br className="pub-author-break" />
                      </>
                    ) : (
                      ", "
                    )}
                  </>
                )}
              </Fragment>
            ))}
          </p>
          <p className="pub-affiliations">
            {publication.affiliations.map((affiliation) => (
              <span key={affiliation.mark}>
                <sup>{affiliation.mark}</sup>
                {affiliation.name}
              </span>
            ))}
          </p>
          <div className="pub-links">
            {publication.links.map((link) => (
              <Link
                key={link.label}
                className="pill-btn"
                to={link.href}
                target="_blank"
                rel="noopener noreferrer"
              >
                {link.label}
              </Link>
            ))}
            {publication.abstract && (
              <button
                type="button"
                className={`pill-btn pub-abstract-toggle ${showAbstract ? "active" : ""}`}
                onClick={() => setShowAbstract((open) => !open)}
                aria-expanded={showAbstract}
                aria-controls={abstractId}
              >
                Abstract
                <svg
                  className="pub-abstract-chevron"
                  width="12"
                  height="12"
                  viewBox="0 0 12 12"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.75"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d="M2.5 4.5 6 8l3.5-3.5" />
                </svg>
              </button>
            )}
          </div>
        </div>
      </div>
      {publication.abstract && (
        <div
          id={abstractId}
          className={`pub-abstract-wrapper ${showAbstract ? "expanded" : ""}`}
        >
          <div className="pub-abstract-inner">
            <div className="pub-abstract-panel">
              <p className="pub-abstract">{publication.abstract}</p>
            </div>
          </div>
        </div>
      )}
    </article>
  );
};

const ExperienceRow = ({ experience, isExpanded, onToggle }) => {
  const detailsId = useId();
  const logo = orgLogos[experience.org];

  return (
    <article
      className={`ledger-row ${isExpanded ? "expanded" : ""} ${experience.incoming ? "incoming" : ""}`}
    >
      <button
        type="button"
        className="ledger-trigger"
        onClick={onToggle}
        aria-expanded={isExpanded}
        aria-controls={detailsId}
      >
        <div className="ledger-date-col">
          <span className="ledger-dates">{experience.dates}</span>
          {experience.location && (
            <span className="ledger-location">{experience.location}</span>
          )}
        </div>
        <div className="ledger-logo-col">
          {logo && (
            <span className={`logo-chip ledger-logo-chip ${logo.wide ? "ledger-logo-chip--wide" : ""}`}>
              <img src={logo.src} alt="" aria-hidden="true" />
            </span>
          )}
        </div>
        <div className="ledger-main">
          <h3 className="ledger-title">{experience.title}</h3>
          <p className="ledger-org">{experience.org}</p>
          {experience.summary && (
            <div className={`ledger-summary-wrap ${isExpanded ? "hidden" : ""}`}>
              <p className="ledger-summary">{experience.summary}</p>
            </div>
          )}
        </div>
        <span className="ledger-toggle" aria-hidden="true">
          <svg
            width="14"
            height="14"
            viewBox="0 0 14 14"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.75"
            strokeLinecap="round"
          >
            <line x1="2" y1="7" x2="12" y2="7" />
            <line
              className="ledger-toggle-vertical"
              x1="7"
              y1="2"
              x2="7"
              y2="12"
            />
          </svg>
        </span>
      </button>
      <div
        id={detailsId}
        className={`ledger-details-wrapper ${isExpanded ? "expanded" : ""}`}
      >
        <div className="ledger-details-inner">
          <div className="ledger-details-grid">
            <ul className="ledger-details">
              {experience.details.map((detail, i) => (
                <li key={i}>{detail}</li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </article>
  );
};

const About = () => {
  const [expandedIds, setExpandedIds] = useState(() => new Set());

  const researchExperiences = experiences.filter((exp) => exp.group === "research");
  const experiencesList = experiences.filter((exp) => exp.group === "experience");

  const toggleRow = (id) => () => {
    setExpandedIds((current) => {
      const next = new Set(current);
      if (next.has(id)) {
        next.delete(id);
      } else {
        next.add(id);
      }
      return next;
    });
  };

  return (
    <>
      <section id="about" className="section section-divider">
        <div className="section-inner">
          <div className="section-header">
            <h2 className="section-title">About</h2>
          </div>
          <div className="about-intro">
            <p>
              I am passionate about <strong>multimodal large language models</strong>: models that understand and generate across text, images, and other modalities.
            </p>
            <p>
              I thrive in collaborative research environments and enjoy integrating new tools and methods into my work. Outside of research, I love travel photography and astrophotography.
            </p>
          </div>
          <dl className="highlights-strip">
            {highlights.map((item) => (
              <div className="highlight-item" key={item.label}>
                <dt>{item.label}</dt>
                <dd>{item.value}</dd>
              </div>
            ))}
          </dl>
        </div>
      </section>

      <section id="experiences" className="section section-divider">
        <div className="section-inner">
          <div className="section-header">
            <h2 className="section-title">Experiences</h2>
            <span className="section-meta">{experiencesList.length} roles</span>
          </div>
          <div className="ledger">
            {experiencesList.map((exp) => (
              <ExperienceRow
                key={exp.id}
                experience={exp}
                isExpanded={expandedIds.has(exp.id)}
                onToggle={toggleRow(exp.id)}
              />
            ))}
          </div>
        </div>
      </section>

      <section id="research" className="section section-divider">
        <div className="section-inner">
          <div className="section-header">
            <h2 className="section-title">Research</h2>
            <span className="section-meta">{researchExperiences.length} roles</span>
          </div>
          <div className="ledger">
            {researchExperiences.map((exp) => (
              <ExperienceRow
                key={exp.id}
                experience={exp}
                isExpanded={expandedIds.has(exp.id)}
                onToggle={toggleRow(exp.id)}
              />
            ))}
          </div>
        </div>
      </section>

      <section id="publications" className="section section-divider">
        <div className="section-inner">
          <div className="section-header">
            <h2 className="section-title">Publications</h2>
          </div>
          <div className="pub-list">
            {publications.map((publication) => (
              <PublicationCard key={publication.title} publication={publication} />
            ))}
          </div>
        </div>
      </section>
    </>
  );
};

export default About;
