--[==========================================[--
              Lua Script for MKCT
--]==========================================]--

local clean_data  = false
local run_moments = false
local run_mkct    = false
local push        = false
local scheme      = "basic"
if #arg == 0 then
  clean_data  = true
  run_moments = true
  run_mkct    = true
  push        = true
  scheme      = "full"
else
  for _, flag in ipairs(arg) do
    if     flag == "--moments"      then
      clean_data = true
      run_moments = true
    elseif flag == "--mkct"         then
      run_mkct   = true
    elseif flag == "--push"         then
      push       = true
    elseif flag == "--clean"        then
      clean_data = true
    elseif flag == "--scheme=full"  then
      scheme      = "full"
    elseif flag == "--scheme=basic" then
      scheme      = "basic"
    elseif flag == "--all"          then
      clean_data  = true
      run_moments = true
      run_mkct    = true
      push        = true
      scheme      = "full"
    end
  end
end

local function format_time(seconds)
  local hours = math.floor(seconds / 3600)
  local mins = math.floor((seconds % 3600) / 60)
  local secs = seconds % 60
  return string.format("%02d:%02d:%02d", hours, mins, secs)
end


local model_coupling_int = {
  "01-spin_boson_linear",
  "02-spin_boson_quad",
  "03-spin_boson_linear_quad",
}
local model_para_robust = {
  "XX-parameter_regimes/00-base_line",
  "XX-parameter_regimes/01-slow_system",
  "XX-parameter_regimes/02-no_bias",
  "XX-parameter_regimes/03-fast_bath",
  "XX-parameter_regimes/04-slow_bath",
  "XX-parameter_regimes/05-llowT",
  "XX-parameter_regimes/05-lowT",
  "XX-parameter_regimes/06-highT",
  "XX-parameter_regimes/06-hhighT",
  "XX-parameter_regimes/07-weak_coupling",
  "XX-parameter_regimes/08-strong_coupling"
}
local model_list = {}
if scheme == "basic" or scheme == "full" then
  for _, v in ipairs(model_coupling_int) do table.insert(model_list, v) end
end
if scheme == "param" or scheme == "full" then
  for _, v in ipairs(model_para_robust)  do table.insert(model_list, v) end
end

-- os.execute("script MKCT.log")
local start_overall = os.time()

-- 0. CLEAN DATA
local clean_cmd = "rm -rf *.log *.dat *.pdf && rm -rf ./cache"
if clean_data then
  for i, path in ipairs(model_list) do
    os.execute(
      string.format("cd %q/moments && " .. clean_cmd, path))
    os.execute(
      string.format("cd %q/mkct    && " .. clean_cmd, path))
    --[======================================[--
    os.execute(
      string.format("cd %q/CF-MKCT && " .. clean_cmd, path))
    --]======================================]--
  end
end

-- 1. CALCULATING MOMENTS
if run_moments then
  local start_moments = os.time()
  for i, path in ipairs(model_list) do
    print(string.format("[%02d/%02d] Calculating Moments", i, #model_list))
    os.execute(string.format("cd %q/moments && python main.py", path))
  end
  print("Finished moments. Time used: " ..
        format_time(os.difftime(os.time(), start_moments)))
end

-- 2. MKCT PLOTTING
if run_mkct then
  local start_mkct = os.time()
  for i, path in ipairs(model_list) do
    print(string.format("[%02d/%02d] MKCT Plotting", i, #model_list))
    os.execute(string.format("cd %q/mkct &&    " .. clean_cmd .. " && " ..
                             "python run_mkct.py", path))
    --[======================================[--
    os.execute(string.format("cd %q/CF-MKCT && " .. clean_cmd .. " && "..
                             "python cf.py",       path))
    --]======================================]--
    if push then
      os.execute(string.format("cp %q/mkct/*.pdf ../context/figure/", path))
      --[====================================[--
      os.execute(string.format("cp %q/CF-MKCT/*.pdf ../context/figure/", path))
      --]====================================]--
    end
  end
  print("Finished plotting (MKCT). Time used: " ..
        format_time(os.difftime(os.time(), start_mkct)))
end

-- Final summary
local total_time = os.difftime(os.time(), start_overall)
if run_moments or run_mkct then
  print("\nAll requested tasks completed in " .. format_time(total_time))
end
-- os.execute("exit")
