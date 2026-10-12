--[==========================================[--
              Lua Script for MKCT
--]==========================================]--

local clean_data  = false
local run_moments = false
local run_heom    = false
local run_sh      = false
local run_mkct    = false
local push        = false
if #arg == 0 then
  clean_data  = true
  run_moments = true
  run_heom    = true
  run_sh      = true
  run_mkct    = true
  push        = true
else
  for _, flag in ipairs(arg) do
    if     flag == "--clean"   then
      clean_data  = true
    elseif flag == "--moments" then
      clean_data  = true
      run_moments = true
    elseif flag == "--heom"    then
      run_heom    = true
    elseif flag == "--sh"      then
      run_sh      = true
    elseif flag == "--mkct"    then
      run_mkct    = true
    elseif flag == "--push"    then
      push        = true
    elseif flag == "--all"     then
      clean_data  = true
      run_moments = true
      run_heom    = true
      run_sh      = true
      run_mkct    = true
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
  print("[1/5] Calculating Moments")
  os.execute("python moments.py")
  print("Finished moments. Time used: " ..
        format_time(os.difftime(os.time(), start_moments)))
end

-- 2. REFERENCE DYNAMICS (HEOM / EXTENDED HEOM)
if run_heom then
  local start_heom = os.time()
  print("[2/5] Reference dynamics (HEOM)")
  os.execute("python heom.py")
  print("Finished HEOM. Time used: " ..
        format_time(os.difftime(os.time(), start_heom)))
end

-- 3. SURFACE-HOPPING REFERENCE DYNAMICS (MASH / FSSH)
if run_sh then
  local start_sh = os.time()
  print("[3/5] Surface-hopping reference (MASH / FSSH)")
  os.execute("python sh.py")
  print("Finished surface hopping. Time used: " ..
        format_time(os.difftime(os.time(), start_sh)))
end

-- 4. MKCT CALCULATION & PLOTTING
if run_mkct then
  local start_mkct = os.time()
  print("[4/5] MKCT Calculation (matrix form)")
  os.execute("python mkct_matrix.py")
  print("[4/5] MKCT Calculation (scalar form)")
  os.execute("python mkct_scalar.py")
  print("[5/5] MKCT Plotting")
  os.execute("python FIG3@robustness.py")
  os.execute("python FIG2@reference.py")
  print("Finished MKCT. Time used: " ..
        format_time(os.difftime(os.time(), start_mkct)))
end

-- 5. PUSH FIGURES
if push then
  os.execute("mkdir -p ../context/figures && cp output/figures/*.pdf ../context/figures/")
end

-- Final summary
local total_time = os.difftime(os.time(), start_overall)
if run_moments or run_heom or run_sh or run_mkct then
  print("\nAll requested tasks completed in " .. format_time(total_time))
end
-- os.execute("exit")
