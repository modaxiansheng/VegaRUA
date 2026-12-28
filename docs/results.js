window.GRASP_RESULTS = [
  {
    title: "What changes on identical starts?",
    description: "We score the same 960 LIBERO starts under both Gemma 4 interfaces. The first two rows compare success across versions. The third compares the advantage of showing numbered images over text. The last row uses the 170 starts with the same candidate pair and an accepted pick in all eight runs.",
    columns: ["Outcome", "Original", "Revised", "Change (pp)", "95% interval (pp)", "p"],
    rows: [
      ["Success · text", "405 / 960", "377 / 960", "−2.92", "[−9.90, 3.54]", ".43858"],
      ["Success · show", "415 / 960", "499 / 960", "+8.75", "[4.69, 13.23]", ".00021"],
      ["Image gain", "10 / 960", "122 / 960", "+11.67", "[3.65, 20.52]", ".00976"],
      ["Reduction in response", "8 / 170", "62 / 170", "+31.76", "[6.52, 58.82]", ".04785"]
    ],
    note: "The revised results were known when we planned the comparison. We tested the image gain first and the change in response second. Removing all four reset indices affected by technical replacements gives p = .02176 and .09131 respectively. The second comparison is sensitive to exclusions."
  },
  {
    title: "Does the robot finish the task?",
    description: "Text and show both retain the ordinary cameras. Show adds a numbered scene and crops to eligible tool replies. The first two rows share distributed states 16–39. The next two share the fresh resets 50–73. The final row tests four LIBERO-PRO perturbations.",
    columns: ["Model · interface · starts", "Text", "Show", "Gain (pp)", "95% interval (pp)", "p"],
    rows: [
      ["Qwen3.8 · original · distributed", "396 / 960", "486 / 960", "+9.38", "[4.69, 14.48]", ".00018"],
      ["Gemma 4 · original · distributed", "405 / 960", "408 / 960", "+0.31", "[−3.96, 4.17]", ".92953"],
      ["Gemma 4 · original · fresh", "405 / 960", "415 / 960", "+1.04", "[−3.23, 5.10]", ".68670"],
      ["Gemma 4 · revised · fresh", "377 / 960", "499 / 960", "+12.71", "[4.48, 21.67]", ".00559"],
      ["Gemma 4 · revised · PRO", "329 / 800", "386 / 800", "+7.13", "[1.63, 13.13]", ".01983"]
    ],
    note: "Each row reports the ordinary recommendation. The five evaluations include 19,840 distinct episodes across all conditions. The same-start analysis above reuses four revised conditions. No episode is counted twice in that total."
  },
  {
    title: "How much does a recommendation matter?",
    description: "We favor the original second object and measure the change in how often the robot picks it. The gap is the response under text minus the response with images. Each row uses its own set of four-way matches.",
    columns: ["LIBERO · matched starts", "Pairs", "Text (pp)", "Show (pp)", "Gap (pp)", "p for gap"],
    rows: [
      ["Qwen3.8 · original · distributed", "248", "+41.13", "+20.56", "+20.56", ".04871"],
      ["Gemma 4 · original · distributed", "201", "+28.36", "+23.88", "+4.48", ".60156"],
      ["Gemma 4 · original · fresh", "199", "+22.11", "+19.60", "+2.51", ".82813"],
      ["Gemma 4 · revised · fresh", "226", "+36.28", "−0.88", "+37.17", ".01025"]
    ],
    note: "On the revised interface, ordinary images also improve correct picks over a text warning by 100 of 239 (+41.84 pp, p = .00391). Qwen’s gap has p = .05188 after removing every index with a retry. These selected trajectories include 16 or 17 tasks per row."
  },
  {
    title: "Does Gemma choose the right object either way?",
    description: "In 132 starts out of the 170 shared matches, exactly one candidate is a goal object in all eight runs. We count picks of that object under a helpful recommendation, a misleading recommendation or both.",
    columns: ["Interface · feedback", "Helpful", "Misleading", "Both"],
    rows: [
      ["Original · text", "99 / 132", "59 / 132", "52 / 132"],
      ["Original · show", "122 / 132", "91 / 132", "91 / 132"],
      ["Revised · text", "91 / 132", "36 / 132", "29 / 132"],
      ["Revised · show", "117 / 132", "116 / 132", "110 / 132"]
    ],
    note: "The three columns share starts. Correct recommendations can still be lost. An accepted pick can fail to lift the target. All results are from simulation. Intervals resample tasks and the two-sided tests flip task totals. Changes in rates are expressed in percentage points (pp)."
  }
]
