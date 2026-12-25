import "./MyWork.css";
import mywork_data from "../../assets/mywork_data";
import { Link } from "react-router-dom";

const MyWork = () => {
  return (
    <section id="mywork" className="section section-divider">
      <div className="section-inner">
        <div className="section-header">
          <h2 className="section-title">Projects</h2>
          <Link
            className="section-action"
            to="https://github.com/mjang01011"
            target="_blank"
            rel="noopener noreferrer"
          >
            View on GitHub
            <svg width="13" height="13" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M3.5 8.5 8.5 3.5" />
              <path d="M4.5 3.5h4v4" />
            </svg>
          </Link>
        </div>

        <div className="projects-grid">
          {mywork_data.map((work) => (
            <Link
              key={work.name}
              className="project-card"
              to={work.link}
              target="_blank"
              rel="noopener noreferrer"
            >
              <div className="project-media">
                <img src={work.img} alt={work.name} />
              </div>
              <div className="project-body">
                <div className="project-title-row">
                  <h3 className="project-name">{work.name}</h3>
                  <svg
                    className="project-arrow"
                    width="15"
                    height="15"
                    viewBox="0 0 12 12"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.75"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    aria-hidden="true"
                  >
                    <path d="M3.5 8.5 8.5 3.5" />
                    <path d="M4.5 3.5h4v4" />
                  </svg>
                </div>
                <p className="project-stack">{work.stack}</p>
              </div>
            </Link>
          ))}
        </div>
      </div>
    </section>
  );
};

export default MyWork;
