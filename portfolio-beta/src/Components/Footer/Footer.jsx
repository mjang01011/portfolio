import "./Footer.css";
import { Link } from "react-router-dom";

const Footer = () => {
  return (
    <footer className="footer">
      <div className="section-inner footer-inner">
        <p className="footer-copy">© 2026 Michael Jang</p>
        <div className="footer-links">
          <Link
            to="https://www.linkedin.com/in/michaeljkjang/"
            target="_blank"
            rel="noopener noreferrer"
          >
            LinkedIn
          </Link>
          <Link
            to="https://github.com/mjang01011"
            target="_blank"
            rel="noopener noreferrer"
          >
            GitHub
          </Link>
          <Link
            to="https://scholar.google.com/citations?user=LizEmAIAAAAJ&hl=en"
            target="_blank"
            rel="noopener noreferrer"
          >
            Google Scholar
          </Link>
        </div>
      </div>
    </footer>
  );
};

export default Footer;
