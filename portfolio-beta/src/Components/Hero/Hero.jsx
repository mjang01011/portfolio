import "./Hero.css";
import logo_github from "../../assets/logo_github.png";
import logo_linkedin from "../../assets/logo_linkedin.png";
import profile_img from "../../assets/headshot.jpeg";
import stanford_logo from "../../assets/stanford_logo.png";
import duke_logo from "../../assets/duke_logo.png";
import GoogleScholarIcon from "../Icons/GoogleScholarIcon";
import { Link } from "react-router-dom";

const Hero = () => {
  return (
    <section className="hero" id="hero">
      <div className="section-inner hero-inner">
        <div className="hero-image-wrap">
          <img src={profile_img} alt="Michael Jang" className="hero-image" />
        </div>
        <div className="hero-text">
          <h1>Michael Jang</h1>
          <p className="hero-tagline">
            <strong>MSCS @ Stanford</strong>, specializing in <strong>ML/AI</strong>.
          </p>
          <div className="hero-bio">
            <p>
              <span className="logo-chip hero-bio-chip">
                <img src={stanford_logo} alt="Stanford" />
              </span>
              <span>MS Computer Science, Stanford &apos;27</span>
            </p>
            <p>
              <span className="logo-chip hero-bio-chip">
                <img src={duke_logo} alt="Duke" />
              </span>
              <span>BSE Electrical &amp; Computer Engineering &amp; CS, Duke &apos;25</span>
            </p>
          </div>
          <div className="hero-actions">
            <Link
              className="pill-btn pill-btn--primary hero-resume-btn"
              to="https://drive.google.com/file/d/1cRpAN6bhvlZQcMYLHNT41880Fo21kNKv/view?usp=sharing"
              target="_blank"
              rel="noopener noreferrer"
            >
              View Resume
              <svg width="13" height="13" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M3.5 8.5 8.5 3.5" />
                <path d="M4.5 3.5h4v4" />
              </svg>
            </Link>
            <Link
              className="pill-btn hero-social-pill"
              to="https://scholar.google.com/citations?user=LizEmAIAAAAJ&hl=en"
              target="_blank"
              rel="noopener noreferrer"
            >
              <GoogleScholarIcon className="hero-social-icon" />
              Scholar
            </Link>
            <Link
              className="pill-btn hero-social-pill"
              to="https://github.com/mjang01011"
              target="_blank"
              rel="noopener noreferrer"
            >
              <img src={logo_github} alt="" aria-hidden="true" className="hero-social-icon" />
              GitHub
            </Link>
            <Link
              className="pill-btn hero-social-pill"
              to="https://www.linkedin.com/in/michaeljkjang/"
              target="_blank"
              rel="noopener noreferrer"
            >
              <img src={logo_linkedin} alt="" aria-hidden="true" className="hero-social-icon" />
              LinkedIn
            </Link>
          </div>
        </div>
      </div>
    </section>
  );
};

export default Hero;
