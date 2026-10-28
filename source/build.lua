--[==========================================[--
              Lua Script for MKCT
--]==========================================]--

local clean_data  = false
local run_moments = false
local run_mkct    = false
local push        = false
if #arg == 0 then
  clean_data  = true
  run_moments = true
  run_mkct    = true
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
    elseif flag == "--push"    then
      push        = true
    elseif flag == "--all"     then
      clean_data  = true
      run_moments = true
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
             "output/figures/*")
  -- output/data holds the results together with the moments; keep the symbolic
  -- moment reference (output/data/moments.backup), a local artifact.
  os.execute("find output/data -mindepth 1 -maxdepth 1 " ..
             "! -name moments.backup -exec rm -rf {} +")
end

-- 1. CALCULATING MOMENTS
if run_moments then
  local start_moments = os.time()
  print("[1/3] Calculating Moments")
  os.execute("python moments.py")
  print("Finished moments. Time used: " ..
        format_time(os.difftime(os.time(), start_moments)))
end

-- 2. REFERENCE DATA (produced in the companion dmrg4oqs / sh4oqs repos)
local start_ref = os.time()
print("[2/3] Linking the reference data (HEOM, surface hopping)")
os.execute("bash tools/link_heom.sh")
os.execute("bash tools/link_sh.sh")
print("Finished linking reference data. Time used: " ..
      format_time(os.difftime(os.time(), start_ref)))

-- 4. MKCT CALCULATION & PLOTTING
if run_mkct then
  local start_mkct = os.time()
  print("[3/3] MKCT Calculation (matrix, else scalar, by available moments)")
  os.execute("python mkct.py")
  print("[3/3] Reference basis correlation matrix and plotting")
  os.execute("python reference.py")
  -- Only the MKCT figures live here; the surface-hopping and tDMRG figures
  -- are generated in their own repositories from the synced scripts.
  os.execute("python FIG0@corrmat.py -method mkct")
  os.execute("python FIG4@robustness.py -group mkct")
  os.execute("python FIG3@reference.py")
  print("Finished MKCT. Time used: " ..
        format_time(os.difftime(os.time(), start_mkct)))
end

-- 5. PUSH FIGURES
if push then
  os.execute("mkdir -p ../context/figures && cp output/figures/*.pdf ../context/figures/")
end

-- Final summary
local total_time = os.difftime(os.time(), start_overall)
if run_moments or run_mkct then
  print("\nAll requested tasks completed in " .. format_time(total_time))
end
-- os.execute("exit")
