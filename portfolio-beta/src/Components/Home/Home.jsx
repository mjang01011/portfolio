import Hero from "../Hero/Hero";
import About from "../About/About";
import Skills from "../Skills/Skills";
import MyWork from "../MyWork/MyWork";
import Blogs from "../Blogs/Blogs";
import { SHOW_BLOG } from "../../config";

const Home = () => {
  return (
    <>
      <Hero />
      <About />
      <Skills />
      <MyWork />
      {SHOW_BLOG && <Blogs />}
    </>
  );
};

export default Home;
