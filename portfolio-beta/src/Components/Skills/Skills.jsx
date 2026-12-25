import "./Skills.css";
import { Fragment } from "react";

const skillGroups = [
  { type: "Languages", items: ["Python", "Java", "JavaScript"] },
  { type: "ML & Data Science", items: ["PyTorch", "Pandas", "NumPy", "Scikit-learn"] },
  { type: "Web Development", items: ["React.js", "Node.js", "Express.js"] },
  { type: "Databases", items: ["SQL", "MongoDB"] },
  { type: "Tools", items: ["Git", "wandb"] },
];

const Skills = () => {
  return (
    <section id="skills" className="section section-divider">
      <div className="section-inner">
        <div className="section-header">
          <h2 className="section-title">Skills</h2>
        </div>
        <dl className="skills-list">
          {skillGroups.map((group) => (
            <div className="skill-row" key={group.type}>
              <dt className="skill-type">{group.type}</dt>
              <dd className="skill-items">
                {group.items.map((item, idx) => (
                  <Fragment key={item}>
                    <span>{item}</span>
                    {idx < group.items.length - 1 && (
                      <span className="skill-sep" aria-hidden="true">·</span>
                    )}
                  </Fragment>
                ))}
              </dd>
            </div>
          ))}
        </dl>
      </div>
    </section>
  );
};

export default Skills;
