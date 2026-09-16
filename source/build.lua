--[==========================================[--
              Lua Script for MKCT
--]==========================================]--

local clean_data  = false
local run_moments = false
local run_mkct    = false
local run_heom    = false
local push        = false
if #arg == 0 then
  clean_data  = true
  run_moments = true
  run_mkct    = true
  run_heom    = true
  push        = true
else
  for _, flag in ipairs(arg) do
    if     flag == "--clean"   then
      clean_data  = true
    elseif flag == "--moments" then
      clean_data  = true
      run_moments = true
    elseif flag == "--mkct"    then
      run_mkct    = true
    elseif flag == "--heom"    then
      run_heom    = true
    elseif flag == "--push"    then
      push        = true
    elseif flag == "--all"     then
      clean_data  = true
      run_moments = true
      run_mkct    = true
      run_heom    = true
      push        = true
    end
  end
end

local function format_time(seconds)
  local hours = math.floor(seconds / 3600)
  local mins  = math.floor(seconds % 3600 / 60)
  local secs  = seconds % 60
  return string.format("%02d:%02d:%02d", hours, mins, secs)
end

-- os.execute("script MKCT.log")
local start_overall = os.time()

-- 0. CLEAN DATA
if clean_data then
  os.execute("rm -rf output/cache/*   " ..
             "output/moments/* " ..
             "output/data/*    " ..
             "output/figures/*")
end

-- 1. CALCULATING MOMENTS
if run_moments then
  local start_moments = os.time()
  print("[1/4] Calculating Moments")
  os.execute("python moments.py")
  print("Finished moments. Time used: " ..
        format_time(os.difftime(os.time(), start_moments)))
end

-- 2. MKCT CALCULATION & PLOTTING
if run_mkct then
  local start_mkct = os.time()
  print("[2/4] MKCT Calculation (matrix form)")
  os.execute("python mkct_matrix.py")
  print("[3/4] MKCT Calculation (scalar form)")
  os.execute("python mkct_scalar.py")
  print("[4/4] MKCT Plotting")
  os.execute("python npzplot.py")
  print("Finished MKCT. Time used: " ..
        format_time(os.difftime(os.time(), start_mkct)))
end

-- 3. REFERENCE DYNAMICS (HEOM / EXTENDED HEOM)
if run_heom then
  local start_heom = os.time()
  print("Calculating reference dynamics (HEOM)")
  os.execute("python heom.py")
  print("Finished HEOM. Time used: " ..
        format_time(os.difftime(os.time(), start_heom)))
end

-- 4. PUSH FIGURES
if push then
  os.execute("cp output/figures/*.pdf ../context/figure/")
end

-- Final summary
local total_time = os.difftime(os.time(), start_overall)
if run_moments or run_mkct or run_heom then
  print("\nAll requested tasks completed in " .. format_time(total_time))
end
-- os.execute("exit")
