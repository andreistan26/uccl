vim.api.nvim_create_autocmd("FileType", {
  pattern = { "cpp", "c", "cc", "cxx", "h", "hpp", "c++", "cuda" },
  callback = function()
	vim.opt_local.tabstop = 2
	vim.opt_local.shiftwidth = 2
  end,
})

