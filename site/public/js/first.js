// Runs before the page is drawn. The moving stage is for browsers that can draw it and for people
// who have not asked for less motion; everyone else gets the same story as an ordinary page, and so
// do very low windows, where the stage has no room for its captions. ?calm asks for it by hand.
if (window.WebGL2RenderingContext && innerHeight >= 480 && !matchMedia("(prefers-reduced-motion: reduce)").matches && !/[?&]calm\b/.test(location.search))
  document.documentElement.classList.add("live");
document.documentElement.classList.add("js");
