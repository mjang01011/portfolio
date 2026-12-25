import "./NavBar.css";
import { useEffect, useState } from "react";
import logo_github from "../../assets/logo_github.png";
import logo_linkedin from "../../assets/logo_linkedin.png";
import GoogleScholarIcon from "../Icons/GoogleScholarIcon";
import { Link } from "react-router-dom";
import { useTheme } from "../../context/ThemeContext";
import { SHOW_BLOG } from "../../config";

const SECTION_LINKS = [
  { id: "about", label: "About" },
  { id: "experiences", label: "Experiences" },
  { id: "research", label: "Research" },
  { id: "publications", label: "Publications" },
  { id: "skills", label: "Skills" },
  { id: "mywork", label: "Projects" },
  ...(SHOW_BLOG ? [{ id: "blog", label: "Blog" }] : []),
];

const NavBar = () => {
  const { isDark, toggleTheme } = useTheme();
  const [activeId, setActiveId] = useState("");
  const [menuOpen, setMenuOpen] = useState(false);

  useEffect(() => {
    const elements = SECTION_LINKS.map((s) => document.getElementById(s.id)).filter(Boolean);
    if (elements.length === 0) return;

    const updateActive = () => {
      if (window.scrollY < 140) {
        setActiveId("");
        return;
      }
      const marker = 140;
      let current = "";
      for (const el of elements) {
        if (el.getBoundingClientRect().top <= marker) {
          current = el.id;
        }
      }
      setActiveId(current);
    };

    const handleResize = () => {
      if (window.innerWidth > 720) setMenuOpen(false);
    };

    updateActive();
    window.addEventListener("scroll", updateActive, { passive: true });
    window.addEventListener("resize", handleResize);

    return () => {
      window.removeEventListener("scroll", updateActive);
      window.removeEventListener("resize", handleResize);
    };
  }, []);

  const scrollToSection = (id) => {
    setMenuOpen(false);
    const element = document.getElementById(id);
    if (!element) return;
    if (id === "hero") {
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }
    const headerOffset = 68;
    const elementPosition = element.getBoundingClientRect().top;
    const offsetPosition = elementPosition + window.scrollY - headerOffset;

    window.scrollTo({
      top: offsetPosition,
      behavior: "smooth",
    });
  };

  return (
    <nav className="navbar" aria-label="Primary">
      <div className="navbar-inner">
        <button
          type="button"
          className="nav-brand"
          onClick={() => scrollToSection("hero")}
        >
          Michael Jang
        </button>

        <ul className="nav-menu">
          {SECTION_LINKS.map((item) => (
            <li key={item.id}>
              <button
                type="button"
                className={`nav-item-btn ${activeId === item.id ? "active" : ""}`}
                onClick={() => scrollToSection(item.id)}
              >
                {item.label}
              </button>
            </li>
          ))}
        </ul>

        <div className="nav-right">
          <button
            type="button"
            className="theme-toggle"
            onClick={toggleTheme}
            aria-label={isDark ? "Switch to light mode" : "Switch to dark mode"}
          >
            {isDark ? (
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <circle cx="12" cy="12" r="5" />
                <line x1="12" y1="1" x2="12" y2="3" />
                <line x1="12" y1="21" x2="12" y2="23" />
                <line x1="4.22" y1="4.22" x2="5.64" y2="5.64" />
                <line x1="18.36" y1="18.36" x2="19.78" y2="19.78" />
                <line x1="1" y1="12" x2="3" y2="12" />
                <line x1="21" y1="12" x2="23" y2="12" />
                <line x1="4.22" y1="19.78" x2="5.64" y2="18.36" />
                <line x1="18.36" y1="5.64" x2="19.78" y2="4.22" />
              </svg>
            ) : (
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
              </svg>
            )}
          </button>

          <div className="nav-logo">
            <Link
              className="nav-link"
              to="https://www.linkedin.com/in/michaeljkjang/"
              target="_blank"
              rel="noopener noreferrer"
              aria-label="LinkedIn"
            >
              <img src={logo_linkedin} alt="LinkedIn" />
            </Link>
            <Link
              className="nav-link"
              to="https://github.com/mjang01011"
              target="_blank"
              rel="noopener noreferrer"
              aria-label="GitHub"
            >
              <img src={logo_github} alt="GitHub" />
            </Link>
            <Link
              className="nav-link"
              to="https://scholar.google.com/citations?user=LizEmAIAAAAJ&hl=en"
              target="_blank"
              rel="noopener noreferrer"
              aria-label="Google Scholar"
            >
              <GoogleScholarIcon />
            </Link>
          </div>

          <button
            type="button"
            className="nav-menu-toggle"
            onClick={() => setMenuOpen((open) => !open)}
            aria-label={menuOpen ? "Close navigation menu" : "Open navigation menu"}
            aria-expanded={menuOpen}
            aria-controls="mobile-nav-drawer"
          >
            {menuOpen ? (
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
                <line x1="18" y1="6" x2="6" y2="18" />
                <line x1="6" y1="6" x2="18" y2="18" />
              </svg>
            ) : (
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
                <line x1="4" y1="7" x2="20" y2="7" />
                <line x1="4" y1="12" x2="20" y2="12" />
                <line x1="4" y1="17" x2="20" y2="17" />
              </svg>
            )}
          </button>
        </div>
      </div>

      <div
        id="mobile-nav-drawer"
        className={`nav-mobile-drawer ${menuOpen ? "open" : ""}`}
        aria-hidden={!menuOpen}
      >
        <div className="nav-mobile-drawer-inner">
          <ul className="nav-mobile-links">
            {SECTION_LINKS.map((item) => (
              <li key={item.id}>
                <button
                  type="button"
                  className={`nav-mobile-link ${activeId === item.id ? "active" : ""}`}
                  onClick={() => scrollToSection(item.id)}
                  tabIndex={menuOpen ? 0 : -1}
                >
                  {item.label}
                </button>
              </li>
            ))}
          </ul>
          <div className="nav-mobile-socials">
            <Link
              to="https://www.linkedin.com/in/michaeljkjang/"
              target="_blank"
              rel="noopener noreferrer"
              tabIndex={menuOpen ? 0 : -1}
            >
              LinkedIn
            </Link>
            <Link
              to="https://github.com/mjang01011"
              target="_blank"
              rel="noopener noreferrer"
              tabIndex={menuOpen ? 0 : -1}
            >
              GitHub
            </Link>
            <Link
              to="https://scholar.google.com/citations?user=LizEmAIAAAAJ&hl=en"
              target="_blank"
              rel="noopener noreferrer"
              tabIndex={menuOpen ? 0 : -1}
            >
              Google Scholar
            </Link>
          </div>
        </div>
      </div>
    </nav>
  );
};

export default NavBar;
